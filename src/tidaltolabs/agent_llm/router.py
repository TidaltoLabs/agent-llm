"""统一模型路由门面 `LlmRouter`，支持热重载、降级链与四类强类型客户端。"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import threading
import time
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from tidaltolabs.agent_llm.adapters import (
    AnthropicMessagesAdapter,
    GoogleGenAiAdapter,
    OpenAiCompletionsAdapter,
    OpenAiResponsesAdapter,
    WireApiRegistry,
)
from tidaltolabs.agent_llm.adapters.base import build_request_headers
from tidaltolabs.agent_llm.assembly import (
    DEFAULT_TRANSFORM_REGISTRY,
    AssembledRequest,
    RequestTransformRegistry,
)
from tidaltolabs.agent_llm.assembly import (
    assemble_chat_request as _assemble_chat_request,
)
from tidaltolabs.agent_llm.capabilities import (
    DEFAULT_CAPABILITY_REGISTRY,
    ModelCapabilityRegistry,
    ResolvedCapability,
)
from tidaltolabs.agent_llm.config import ConfigSource, load_config_file, parse_config_dict
from tidaltolabs.agent_llm.errors import LlmError, ModelNotFoundError, SlotNotFoundError
from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY, ProviderPresetRegistry
from tidaltolabs.agent_llm.retry import (
    RetryPolicy,
    compute_backoff_delay,
    is_retryable_error,
    run_with_transient_retry,
)
from tidaltolabs.agent_llm.types import (
    ChatOptions,
    ChatResponse,
    ChatStreamChunk,
    DecisionQuestion,
    DecisionResult,
    EmbeddingResult,
    LlmContentBlock,
    LlmKitConfig,
    LlmMessage,
    ModelKind,
    ModelSpec,
    PingResult,
    ProviderConfig,
    RerankItem,
    RerankResult,
    SlotBinding,
)

DEFAULT_CHAT_SLOT = "chat.main"
DEFAULT_DECISION_SLOT = "decision.default"
DEFAULT_EMBEDDING_SLOT = "embedding.default"
DEFAULT_RERANK_SLOT = "rerank.default"

HttpClientFactory = Callable[
    [ProviderConfig],
    contextlib.AbstractAsyncContextManager[httpx.AsyncClient] | httpx.AsyncClient,
]


class RoutedChatClient:
    """绑定具体槽位或模型的强类型 Chat 客户端。"""

    def __init__(self, router: LlmRouter, target: str, *, is_slot: bool) -> None:
        self._router = router
        self._target = target
        self._is_slot = is_slot

    def _resolve_chain(self) -> tuple[list[tuple[ProviderConfig, ModelSpec]], bool]:
        return self._router._resolve_chain(self._target, expected_kind="chat", is_slot=self._is_slot)

    @property
    def model(self) -> ModelSpec:
        chain, _ = self._resolve_chain()
        return chain[0][1]

    async def stream(
        self,
        messages: Sequence[LlmMessage | Any],
        *,
        tools: Sequence[dict[str, Any]] = (),
        options: ChatOptions | None = None,
        disable_retry: bool = False,
    ) -> AsyncIterator[ChatStreamChunk]:
        chain, _ = self._resolve_chain()
        policy = RetryPolicy(max_attempts=1) if disable_retry else self._router.retry_policy
        sleep = self._router._sleep_fn or asyncio.sleep
        last_exc: Exception | None = None
        for idx, (provider, model) in enumerate(chain):
            adapter = self._router.wire_registry.get_chat(model.api)
            for attempt in range(1, policy.max_attempts + 1):
                emitted_any = False
                try:
                    async with self._router._borrow_http_client(provider) as client:
                        async for chunk in adapter.stream(
                            client=client,
                            provider=provider,
                            model=model,
                            messages=messages,
                            tools=tools,
                            options=options,
                        ):
                            emitted_any = True
                            yield chunk
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    # 一旦已经开始向调用方吐字，绝不静默切换模型重头拼接，直接上抛
                    if emitted_any:
                        raise
                    if attempt < policy.max_attempts and is_retryable_error(exc, policy=policy):
                        delay = compute_backoff_delay(attempt, policy=policy, exc=exc)
                        await sleep(delay)
                        continue
                    if idx == len(chain) - 1:
                        raise
                    break
        if last_exc is not None:
            raise last_exc

    async def complete(
        self,
        messages: Sequence[LlmMessage | Any],
        *,
        tools: Sequence[dict[str, Any]] = (),
        options: ChatOptions | None = None,
        disable_retry: bool = False,
    ) -> ChatResponse:
        chain, _ = self._resolve_chain()
        policy = RetryPolicy(max_attempts=1) if disable_retry else self._router.retry_policy
        sleep = self._router._sleep_fn
        last_exc: Exception | None = None
        for idx, (provider, model) in enumerate(chain):
            adapter = self._router.wire_registry.get_chat(model.api)

            async def _call_one(
                _adapter: Any = adapter,
                _provider: ProviderConfig = provider,
                _model: ModelSpec = model,
            ) -> ChatResponse:
                async with self._router._borrow_http_client(_provider) as client:
                    res: ChatResponse = await _adapter.complete(
                        client=client,
                        provider=_provider,
                        model=_model,
                        messages=messages,
                        tools=tools,
                        options=options,
                    )
                    return res

            try:
                return await run_with_transient_retry(_call_one, policy=policy, sleep_fn=sleep)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if idx == len(chain) - 1:
                    raise
        assert last_exc is not None
        raise last_exc

    async def ping(self, *, timeout_sec: float | None = None) -> PingResult:
        """探测当前绑定 Chat 槽位/模型的 `/models` 可用性（Fail-Open，绝不回传凭据）。"""
        if self._is_slot:
            return await self._router.ping(self._target, timeout_sec=timeout_sec)
        provider, model = self._router._resolve_model_pair(self._target, "chat")
        return await self._router._ping_pair(provider, model, timeout_sec=timeout_sec)


class RoutedDecisionClient:
    """绑定槽位的强类型 Decision 客户端（内置 primary -> fallback -> fail_open）。"""

    def __init__(self, router: LlmRouter, slot: str) -> None:
        self._router = router
        self._slot = slot

    @property
    def is_ready(self) -> bool:
        try:
            chain, _ = self._router._resolve_chain(self._slot, expected_kind="decision", is_slot=True)
            return any(m.api != "noop" for _, m in chain)
        except Exception:
            return False

    async def ping(self, *, timeout_sec: float | None = None) -> PingResult:
        """探测当前绑定 Decision 槽位主模型的 `/models` 可用性（Fail-Open）。"""
        return await self._router.ping(self._slot, timeout_sec=timeout_sec)

    async def decide(
        self,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, DecisionQuestion],
        *,
        min_label_mass: float | None = None,
        timeout_sec: float | None = None,
    ) -> DecisionResult:
        try:
            chain, fail_open = self._router._resolve_chain(self._slot, expected_kind="decision", is_slot=True)
        except SlotNotFoundError:
            return DecisionResult(ok=False, error_code="DECISION_SLOT_UNCONFIGURED")

        last_res = DecisionResult(ok=False, error_code="DECISION_FAILED")
        for provider, model in chain:
            adapter = self._router.wire_registry.get_decision(model.api)
            try:
                async with self._router._borrow_http_client(provider) as client:
                    res = await adapter.decide(
                        client=client,
                        provider=provider,
                        model=model,
                        state=state,
                        questions=questions,
                        min_label_mass=min_label_mass,
                        router_resolver=self._router.chat_by_model,
                        timeout_sec=timeout_sec,
                    )
            except Exception:
                last_res = DecisionResult(ok=False, error_code="DECISION_ADAPTER_EXCEPTION", model=model.model_name)
                continue
            if res.ok:
                return res
            last_res = res

        if not fail_open:
            raise LlmError(last_res.error_code or "DECISION_FAILED", "所有决策模型链路均执行失败")
        return last_res


class RoutedEmbeddingClient:
    """绑定槽位的强类型 Embedding 客户端。"""

    def __init__(self, router: LlmRouter, slot: str) -> None:
        self._router = router
        self._slot = slot

    @property
    def model(self) -> ModelSpec:
        chain, _ = self._router._resolve_chain(self._slot, expected_kind="embedding", is_slot=True)
        return chain[0][1]

    async def ping(self, *, timeout_sec: float | None = None) -> PingResult:
        """探测当前绑定 Embedding 槽位主模型的 `/models` 可用性（Fail-Open）。"""
        return await self._router.ping(self._slot, is_slot=True, timeout_sec=timeout_sec)

    async def embed(
        self,
        texts: Sequence[str],
        *,
        dimensions: int | None = None,
    ) -> EmbeddingResult:
        chain, _ = self._router._resolve_chain(self._slot, expected_kind="embedding", is_slot=True)
        policy = self._router.retry_policy
        sleep = self._router._sleep_fn
        last_exc: Exception | None = None
        for idx, (provider, model) in enumerate(chain):
            adapter = self._router.wire_registry.get_embedding(model.api)

            async def _call_one(
                _adapter: Any = adapter,
                _provider: ProviderConfig = provider,
                _model: ModelSpec = model,
            ) -> EmbeddingResult:
                async with self._router._borrow_http_client(_provider) as client:
                    res: EmbeddingResult = await _adapter.embed(
                        client=client,
                        provider=_provider,
                        model=_model,
                        texts=texts,
                        dimensions=dimensions,
                    )
                    return res

            try:
                return await run_with_transient_retry(_call_one, policy=policy, sleep_fn=sleep)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if idx == len(chain) - 1:
                    raise
        assert last_exc is not None
        raise last_exc


class RoutedRerankClient:
    """绑定槽位的强类型 Rerank 客户端（支持降级链与 Fail-Open 原序返回）。"""

    def __init__(self, router: LlmRouter, slot: str) -> None:
        self._router = router
        self._slot = slot

    @property
    def model(self) -> ModelSpec:
        chain, _ = self._router._resolve_chain(self._slot, expected_kind="rerank", is_slot=True)
        return chain[0][1]

    async def ping(self, *, timeout_sec: float | None = None) -> PingResult:
        """探测当前绑定 Rerank 槽位主模型的 `/models` 可用性（Fail-Open）。"""
        return await self._router.ping(self._slot, is_slot=True, timeout_sec=timeout_sec)

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> RerankResult:
        try:
            chain, fail_open = self._router._resolve_chain(self._slot, expected_kind="rerank", is_slot=True)
        except SlotNotFoundError:
            limit = len(documents) if top_n is None else max(0, min(top_n, len(documents)))
            return RerankResult(
                ok=True,
                items=tuple(RerankItem(index=i, score=0.0, document=documents[i]) for i in range(limit)),
                error_code="RERANK_SLOT_UNCONFIGURED",
                fallback_used=True,
            )

        last_res = RerankResult(ok=False, error_code="RERANK_FAILED")
        for provider, model in chain:
            adapter = self._router.wire_registry.get_rerank(model.api)
            try:
                async with self._router._borrow_http_client(provider) as client:
                    res = await adapter.rerank(
                        client=client,
                        provider=provider,
                        model=model,
                        query=query,
                        documents=documents,
                        top_n=top_n,
                    )
            except Exception:
                last_res = RerankResult(ok=False, error_code="RERANK_ADAPTER_EXCEPTION", model=model.model_name)
                continue
            if res.ok and (not res.fallback_used or (model.api == "noop" and len(chain) == 1)):
                return res
            last_res = res

        if not fail_open:
            raise LlmError(last_res.error_code or "RERANK_FAILED", "所有精排模型链路均执行失败")
        limit = len(documents) if top_n is None else max(0, min(top_n, len(documents)))
        return RerankResult(
            ok=True,
            items=tuple(RerankItem(index=i, score=0.0, document=documents[i]) for i in range(limit)),
            error_code=last_res.error_code,
            fallback_used=True,
        )


class LlmRouter:
    """agent-llm 核心路由器：管理供应商连接池、模型目录、槽位映射与配置热更新。

    连接池策略选型指引：
    - `http_client_factory`：推荐用于每次调用新建并销毁事件循环的短生命周期宿主（如 Celery Worker 的
      `asyncio.run()`），在单次借用内完成客户端创建并在同一循环内关闭，避免 keep-alive socket 跨循环泄漏；
    - `loop_isolated_clients=True`：推荐用于多线程各自运行独立长驻事件循环且共享同一路由器实例的宿主；
      若在短生命周期 `asyncio.run()` 中启用，建议在退出当前循环前显式调用 `await router.aclose_current_loop()`
      （仅当整个路由器生命周期结束不再使用时，才改调用 `aclose()`）。
    """

    def __init__(
        self,
        config: LlmKitConfig,
        *,
        wire_registry: WireApiRegistry | None = None,
        capability_registry: ModelCapabilityRegistry | None = None,
        preset_registry: ProviderPresetRegistry | None = None,
        transform_registry: RequestTransformRegistry | None = None,
        http_client: httpx.AsyncClient | None = None,
        http_client_factory: HttpClientFactory | None = None,
        loop_isolated_clients: bool = False,
        retry_policy: RetryPolicy | None = None,
        sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
    ) -> None:
        self._config = config
        self.capability_registry = capability_registry or DEFAULT_CAPABILITY_REGISTRY
        self.preset_registry = preset_registry or DEFAULT_PRESET_REGISTRY
        self.transform_registry = transform_registry or DEFAULT_TRANSFORM_REGISTRY
        if wire_registry is None:
            wire_registry = WireApiRegistry()
            wire_registry.register_chat(
                "openai-completions",
                OpenAiCompletionsAdapter(
                    capability_registry=self.capability_registry,
                    preset_registry=self.preset_registry,
                    transform_registry=self.transform_registry,
                ),
            )
            wire_registry.register_chat(
                "openai-responses",
                OpenAiResponsesAdapter(
                    capability_registry=self.capability_registry,
                    preset_registry=self.preset_registry,
                    transform_registry=self.transform_registry,
                ),
            )
            wire_registry.register_chat(
                "anthropic-messages",
                AnthropicMessagesAdapter(
                    capability_registry=self.capability_registry,
                    preset_registry=self.preset_registry,
                    transform_registry=self.transform_registry,
                ),
            )
            wire_registry.register_chat(
                "google-genai",
                GoogleGenAiAdapter(
                    capability_registry=self.capability_registry,
                    preset_registry=self.preset_registry,
                    transform_registry=self.transform_registry,
                ),
            )
        else:
            wire_registry.sync_default_registries(
                capability_registry=capability_registry,
                preset_registry=preset_registry,
                transform_registry=transform_registry,
            )
        self.wire_registry = wire_registry
        self.retry_policy = retry_policy or RetryPolicy()
        self._sleep_fn = sleep_fn
        self._external_http_client = http_client
        self._http_client_factory = http_client_factory
        self._loop_isolated_clients = bool(loop_isolated_clients and http_client is None)
        self._owned_clients: dict[str, httpx.AsyncClient] = {}
        self._loop_clients: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, dict[str, httpx.AsyncClient]
        ] = weakref.WeakKeyDictionary()
        self._client_exit_cbs: dict[int, Callable[[], Awaitable[None]]] = {}
        self._inflight_counts: dict[int, int] = {}
        self._retired_clients: dict[int, httpx.AsyncClient] = {}
        self._bg_close_tasks: set[asyncio.Task[None]] = set()
        self._pool_lock = threading.RLock()
        self._unwatch: Any = None
        self._slot_overrides: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
            "agent_llm_slot_overrides",
            default=None,
        )

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        environ: Mapping[str, str] | None = None,
        wire_registry: WireApiRegistry | None = None,
        capability_registry: ModelCapabilityRegistry | None = None,
        preset_registry: ProviderPresetRegistry | None = None,
        transform_registry: RequestTransformRegistry | None = None,
        http_client: httpx.AsyncClient | None = None,
        http_client_factory: HttpClientFactory | None = None,
        loop_isolated_clients: bool = False,
        retry_policy: RetryPolicy | None = None,
        sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
    ) -> LlmRouter:
        """从配置字典快速构造路由器实例。"""
        return cls(
            parse_config_dict(raw, environ=environ),
            wire_registry=wire_registry,
            capability_registry=capability_registry,
            preset_registry=preset_registry,
            transform_registry=transform_registry,
            http_client=http_client,
            http_client_factory=http_client_factory,
            loop_isolated_clients=loop_isolated_clients,
            retry_policy=retry_policy,
            sleep_fn=sleep_fn,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        environ: Mapping[str, str] | None = None,
        wire_registry: WireApiRegistry | None = None,
        capability_registry: ModelCapabilityRegistry | None = None,
        preset_registry: ProviderPresetRegistry | None = None,
        transform_registry: RequestTransformRegistry | None = None,
        http_client: httpx.AsyncClient | None = None,
        http_client_factory: HttpClientFactory | None = None,
        loop_isolated_clients: bool = False,
        retry_policy: RetryPolicy | None = None,
        sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
    ) -> LlmRouter:
        """从本地 YAML 或 JSON 配置文件同步构造路由器实例。"""
        cfg = load_config_file(path, environ=environ)
        return cls(
            cfg,
            wire_registry=wire_registry,
            capability_registry=capability_registry,
            preset_registry=preset_registry,
            transform_registry=transform_registry,
            http_client=http_client,
            http_client_factory=http_client_factory,
            loop_isolated_clients=loop_isolated_clients,
            retry_policy=retry_policy,
            sleep_fn=sleep_fn,
        )

    @classmethod
    async def from_source(
        cls,
        source: ConfigSource,
        *,
        watch: bool = False,
        wire_registry: WireApiRegistry | None = None,
        capability_registry: ModelCapabilityRegistry | None = None,
        preset_registry: ProviderPresetRegistry | None = None,
        transform_registry: RequestTransformRegistry | None = None,
        http_client: httpx.AsyncClient | None = None,
        http_client_factory: HttpClientFactory | None = None,
        loop_isolated_clients: bool = False,
        retry_policy: RetryPolicy | None = None,
        sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
    ) -> LlmRouter:
        """从 ConfigSource 加载并可选开启后台热更新监听。"""
        cfg = await source.load()
        router = cls(
            cfg,
            wire_registry=wire_registry,
            capability_registry=capability_registry,
            preset_registry=preset_registry,
            transform_registry=transform_registry,
            http_client=http_client,
            http_client_factory=http_client_factory,
            loop_isolated_clients=loop_isolated_clients,
            retry_policy=retry_policy,
            sleep_fn=sleep_fn,
        )
        if watch:
            router._unwatch = source.watch(router.reload)
        return router

    @property
    def config(self) -> LlmKitConfig:
        """返回当前生效的不可变配置快照。"""
        return self._config

    def _build_provider_http_client(self, provider: ProviderConfig) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {"timeout": provider.timeout_ms / 1000.0}
        if provider.proxy_url:
            kwargs["proxy"] = provider.proxy_url
        return httpx.AsyncClient(**kwargs)

    async def _create_provider_http_client(self, provider: ProviderConfig) -> httpx.AsyncClient:
        """创建托管 HTTP 客户端；若配置了 `http_client_factory`，兼容 ACM 与普通 AsyncClient。"""
        if self._http_client_factory is None:
            return self._build_provider_http_client(provider)
        produced = self._http_client_factory(provider)
        if isinstance(produced, httpx.AsyncClient):
            return produced
        client = await produced.__aenter__()

        async def _exit() -> None:
            await produced.__aexit__(None, None, None)

        with self._pool_lock:
            self._client_exit_cbs[id(client)] = _exit
        return client

    async def _safe_aclose_client(self, client: httpx.AsyncClient) -> None:
        """安全关闭单个客户端实例（优先执行 ACM 退栈回调），吞掉跨事件循环或底层传输关闭的非致命异常。"""
        cid = id(client)
        with self._pool_lock:
            exit_cb = self._client_exit_cbs.pop(cid, None)
        if exit_cb is not None:
            try:
                await exit_cb()
            except Exception:
                pass
            if not client.is_closed:
                try:
                    await client.aclose()
                except Exception:
                    pass
            return
        if client.is_closed:
            return
        try:
            await client.aclose()
        except Exception:
            pass

    def _collect_closed_loop_clients_locked(self) -> list[httpx.AsyncClient]:
        """在持有 `_pool_lock` 时弹出所有已关闭事件循环的连接池，断开对已结束 loop 的引用链。"""
        stale: list[httpx.AsyncClient] = []
        for lp in [lp for lp in list(self._loop_clients.keys()) if lp.is_closed()]:
            pool = self._loop_clients.pop(lp, {})
            for client in pool.values():
                cid = id(client)
                if client.is_closed and cid not in self._client_exit_cbs:
                    continue
                if self._inflight_counts.get(cid, 0) > 0:
                    self._retired_clients[cid] = client
                else:
                    stale.append(client)
        return stale

    def _schedule_loop_close(self, lp: asyncio.AbstractEventLoop, client: httpx.AsyncClient) -> bool:
        """尝试将非当前活跃事件循环的客户端关闭操作投递回所属 loop 线程执行。"""
        if (client.is_closed and id(client) not in self._client_exit_cbs) or lp.is_closed():
            return False

        def _enqueue() -> None:
            # 即使 client.is_closed 已为 True，只要仍挂有 ACM 退出回调就必须调度退出以免悬空
            coro = self._safe_aclose_client(client)
            try:
                task = lp.create_task(coro)
            except RuntimeError:
                coro.close()
                return
            self._bg_close_tasks.add(task)
            task.add_done_callback(self._bg_close_tasks.discard)

        try:
            lp.call_soon_threadsafe(_enqueue)
            return True
        except RuntimeError:
            return False

    def _get_http_client(self, provider: ProviderConfig) -> httpx.AsyncClient:
        if self._external_http_client is not None:
            return self._external_http_client
        with self._pool_lock:
            current = self._config.providers.get(provider.id)
            if self._loop_isolated_clients:
                loop = asyncio.get_running_loop()
                pool = self._loop_clients.setdefault(loop, {})
                if current == provider:
                    existing = pool.get(provider.id)
                    if existing is not None and not existing.is_closed:
                        return existing
                    client = self._build_provider_http_client(provider)
                    pool[provider.id] = client
                    return client
                temp_client = self._build_provider_http_client(provider)
                self._retired_clients[id(temp_client)] = temp_client
                return temp_client
            if current == provider:
                existing = self._owned_clients.get(provider.id)
                if existing is not None and not existing.is_closed:
                    return existing
                client = self._build_provider_http_client(provider)
                self._owned_clients[provider.id] = client
                return client
            # 热重载期间若持有的仍是旧 ProviderConfig：分配临时客户端并直接挂入退役池，退出借用即释放且不污染当前池
            temp_client = self._build_provider_http_client(provider)
            self._retired_clients[id(temp_client)] = temp_client
            return temp_client

    @contextlib.asynccontextmanager
    async def _borrow_http_client(self, provider: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
        """借用连接池并记录在途引用计数；支持 `http_client_factory` 与 `loop_isolated_clients=True` 协同池化。"""
        if self._http_client_factory is not None and not self._loop_isolated_clients:
            produced = self._http_client_factory(provider)
            if isinstance(produced, httpx.AsyncClient):
                try:
                    yield produced
                finally:
                    await self._safe_aclose_client(produced)
            else:
                async with produced as custom_client:
                    yield custom_client
            return
        if self._external_http_client is not None:
            yield self._external_http_client
            return
        stale_closed: list[httpx.AsyncClient] = []
        if self._loop_isolated_clients:
            with self._pool_lock:
                if self._loop_clients:
                    stale_closed = self._collect_closed_loop_clients_locked()
        for stale_client in stale_closed:
            await self._safe_aclose_client(stale_client)
        need_factory_create = False
        is_stale_provider = False
        client: httpx.AsyncClient | None = None
        with self._pool_lock:
            if self._http_client_factory is not None and self._loop_isolated_clients:
                current = self._config.providers.get(provider.id)
                loop = asyncio.get_running_loop()
                pool = self._loop_clients.setdefault(loop, {})
                if current == provider:
                    existing = pool.get(provider.id)
                    if existing is not None and not existing.is_closed:
                        client = existing
                    else:
                        need_factory_create = True
                else:
                    need_factory_create = True
                    is_stale_provider = True
            else:
                client = self._get_http_client(provider)
        if need_factory_create:
            created = await self._create_provider_http_client(provider)
            discard_created: httpx.AsyncClient | None = None
            stale_replaced: httpx.AsyncClient | None = None
            with self._pool_lock:
                # 工厂异步创建期间可能发生 reload()，重获锁后必须二次校验当前配置未变更
                if is_stale_provider or self._config.providers.get(provider.id) != provider:
                    client = created
                    self._retired_clients[id(created)] = created
                else:
                    loop = asyncio.get_running_loop()
                    pool = self._loop_clients.setdefault(loop, {})
                    existing = pool.get(provider.id)
                    if existing is not None and not existing.is_closed:
                        client = existing
                        discard_created = created
                    else:
                        if existing is not None and id(existing) in self._client_exit_cbs:
                            if self._inflight_counts.get(id(existing), 0) > 0:
                                self._retired_clients[id(existing)] = existing
                            else:
                                stale_replaced = existing
                        pool[provider.id] = created
                        client = created
            if discard_created is not None:
                await self._safe_aclose_client(discard_created)
            if stale_replaced is not None:
                await self._safe_aclose_client(stale_replaced)
        assert client is not None
        with self._pool_lock:
            cid = id(client)
            self._inflight_counts[cid] = self._inflight_counts.get(cid, 0) + 1
        try:
            yield client
        finally:
            retired: httpx.AsyncClient | None = None
            with self._pool_lock:
                remaining = self._inflight_counts.get(cid, 0) - 1
                if remaining <= 0:
                    self._inflight_counts.pop(cid, None)
                    retired = self._retired_clients.pop(cid, None)
                else:
                    self._inflight_counts[cid] = remaining
            if retired is not None:
                await self._safe_aclose_client(retired)

    def _resolve_model_pair(self, model_id: str, expected_kind: ModelKind) -> tuple[ProviderConfig, ModelSpec]:
        model = self._config.models.get(model_id)
        if model is None or model.kind != expected_kind:
            raise ModelNotFoundError(model_id)
        provider = self._config.providers.get(model.provider)
        if provider is None:
            raise ModelNotFoundError(model_id)
        return provider, model

    def _resolve_chain(
        self,
        target: str,
        *,
        expected_kind: ModelKind,
        is_slot: bool,
    ) -> tuple[list[tuple[ProviderConfig, ModelSpec]], bool]:
        if not is_slot:
            return [self._resolve_model_pair(target, expected_kind)], False

        binding: SlotBinding | None = self._config.slots.get(target)
        overrides = self._slot_overrides.get()
        if overrides and target in overrides:
            override_id = overrides[target]
            pair = self._resolve_model_pair(override_id, expected_kind)
            return [pair], (binding.fail_open if binding is not None else False)

        if binding is None or binding.kind != expected_kind:
            raise SlotNotFoundError(target, expected_kind)

        chain = [self._resolve_model_pair(binding.primary, expected_kind)]
        for fb in binding.fallbacks:
            chain.append(self._resolve_model_pair(fb, expected_kind))
        return chain, binding.fail_open

    def list_models(self, *, kind: ModelKind | None = None) -> list[ModelSpec]:
        """列出当前已注册的模型目录（可选按 ModelKind 过滤，供控制台或桌面端选择器使用）。"""
        models = list(self._config.models.values())
        if kind is not None:
            models = [m for m in models if m.kind == kind]
        return models

    def list_slots(self, *, kind: ModelKind | None = None) -> dict[str, SlotBinding]:
        """列出当前逻辑槽位映射（可选按 ModelKind 过滤）。"""
        if kind is None:
            return dict(self._config.slots)
        return {k: v for k, v in self._config.slots.items() if v.kind == kind}

    def switch_slot(
        self,
        slot: str,
        primary: str,
        *,
        fallbacks: Sequence[str] | None = None,
        fail_open: bool | None = None,
    ) -> SlotBinding:
        """原子切换逻辑槽位的首选模型及降级链（服务端统控与桌面端本地切换共用）。"""
        target_model = self._config.models.get(primary)
        if target_model is None or target_model.provider not in self._config.providers:
            raise ModelNotFoundError(primary)

        existing = self._config.slots.get(slot)
        expected_kind = existing.kind if existing is not None else target_model.kind
        if target_model.kind != expected_kind:
            raise ModelNotFoundError(primary)

        eff_fallbacks = tuple(fallbacks) if fallbacks is not None else (existing.fallbacks if existing else ())
        for fb_id in eff_fallbacks:
            self._resolve_model_pair(fb_id, expected_kind)

        eff_fail_open = fail_open if fail_open is not None else (existing.fail_open if existing else False)
        new_binding = SlotBinding(
            slot=slot,
            kind=expected_kind,
            primary=primary,
            fallbacks=eff_fallbacks,
            fail_open=eff_fail_open,
        )
        new_slots = dict(self._config.slots)
        new_slots[slot] = new_binding
        self._config = LlmKitConfig(
            providers=self._config.providers,
            models=self._config.models,
            slots=new_slots,
        )
        return new_binding

    @contextlib.contextmanager
    def override_slot(self, slot: str, model_id: str) -> Iterator[None]:
        """在当前协程上下文内临时覆盖指定槽位的目标模型，并发请求互不干扰。"""
        model = self._config.models.get(model_id)
        if model is None or model.provider not in self._config.providers:
            raise ModelNotFoundError(model_id)
        existing = self._config.slots.get(slot)
        if existing is not None and model.kind != existing.kind:
            raise ModelNotFoundError(model_id)
        current = dict(self._slot_overrides.get() or {})
        current[slot] = model_id
        token = self._slot_overrides.set(current)
        try:
            yield
        finally:
            self._slot_overrides.reset(token)

    def _should_use_slot(self, target: str, *, is_slot: bool | None) -> bool:
        """统一目标解析优先级：override_slot > slot > model（均未命中默认按槽位查失）。"""
        if is_slot is not None:
            return is_slot
        overrides = self._slot_overrides.get()
        if (overrides and target in overrides) or (target in self._config.slots):
            return True
        if target in self._config.models:
            return False
        return True

    def _resolve_target_pair(self, target: str, *, is_slot: bool | None) -> tuple[ProviderConfig, ModelSpec, bool]:
        """解析目标模型或槽位对应的 ProviderConfig、ModelSpec 及最终 is_slot 判定。"""
        overrides = self._slot_overrides.get()
        use_slot = self._should_use_slot(target, is_slot=is_slot)
        if use_slot:
            if overrides and target in overrides:
                model_id = overrides[target]
                found = self._config.models.get(model_id)
                if found is None or found.provider not in self._config.providers:
                    raise ModelNotFoundError(model_id)
                model = found
                provider = self._config.providers[model.provider]
                return provider, model, True
            binding = self._config.slots.get(target)
            if binding is None:
                raise SlotNotFoundError(target)
            provider, model = self._resolve_model_pair(binding.primary, binding.kind)
            return provider, model, True
        found_model = self._config.models.get(target)
        if found_model is None or found_model.provider not in self._config.providers:
            raise ModelNotFoundError(target)
        return self._config.providers[found_model.provider], found_model, False

    def resolve_capability(self, target: str, *, is_slot: bool | None = None) -> ResolvedCapability:
        """解析指定槽位或模型 ID 的运行能力画像（融合四层预设覆盖、override_slot 与 ModelSpec 显式声明）。"""
        provider, model, _ = self._resolve_target_pair(target, is_slot=is_slot)
        preset = self.preset_registry.detect(provider)
        return self.capability_registry.resolve(
            model.model_name,
            provider_preset=preset.id,
            preset_compat=preset.default_compat,
            model_compat=model.compat,
            api=model.api,
            context_window_override=model.context_window,
            max_output_tokens_override=model.max_output_tokens,
        )

    def resolve_context_window(
        self,
        target: str = DEFAULT_CHAT_SLOT,
        *,
        is_slot: bool | None = None,
        default: int | None = None,
    ) -> int:
        """公开解析槽位或模型的有效上下文窗口：显式声明或能力表已登记优先，否则回退调用方兜底值或保守 32K。"""
        cap = self.resolve_capability(target, is_slot=is_slot)
        if cap.window_source is not None:
            return cap.context_window
        if default is not None and default > 0:
            return int(default)
        return cap.context_window

    def assemble_chat_request(
        self,
        target: str,
        messages: Sequence[LlmMessage | Any],
        *,
        tools: Sequence[dict[str, Any]] = (),
        options: ChatOptions | None = None,
        stream: bool = True,
        is_slot: bool | None = None,
    ) -> AssembledRequest:
        """在不发送网络请求的前提下执行五步统一请求组装，供干跑调试与单测自证。"""
        provider, model, _ = self._resolve_target_pair(target, is_slot=is_slot)
        return _assemble_chat_request(
            provider=provider,
            model=model,
            messages=messages,
            tools=tools,
            options=options,
            stream=stream,
            capability_registry=self.capability_registry,
            preset_registry=self.preset_registry,
            transform_registry=self.transform_registry,
        )

    def explain_model(
        self,
        target: str,
        *,
        is_slot: bool | None = None,
        options: ChatOptions | None = None,
        tools: Sequence[dict[str, Any]] = (),
    ) -> dict[str, Any]:
        """输出指定模型或槽位的只读解析与装配诊断报告（零网络请求）。"""
        provider, model, used_slot = self._resolve_target_pair(target, is_slot=is_slot)
        assembled = _assemble_chat_request(
            provider=provider,
            model=model,
            messages=[LlmMessage(role="user", blocks=(LlmContentBlock(type="text", text="ping"),))],
            tools=tools,
            options=options,
            stream=True,
            capability_registry=self.capability_registry,
            preset_registry=self.preset_registry,
            transform_registry=self.transform_registry,
        )
        cap = assembled.resolved_capability
        cap_dict: dict[str, Any] | None = None
        if cap is not None:
            cap_dict = dataclasses.asdict(cap)
            cap_dict["input_modalities"] = sorted(cap.input_modalities)
            cap_dict["known_defects"] = list(cap.known_defects)
            cap_dict["matched"] = list(cap.matched)
            cap_dict["transform_names"] = list(cap.transform_names)
        return {
            "target": target,
            "is_slot": used_slot,
            "model_id": model.id,
            "model_name": model.model_name,
            "provider_id": provider.id,
            "provider_preset": assembled.preset,
            "api": model.api,
            "url": assembled.url,
            "matched_rules": list(assembled.matched_rules),
            "transform_names": list(cap.transform_names) if cap else [],
            "header_keys": sorted(assembled.headers.keys()),
            "param_keys": sorted(assembled.params.keys()),
            "capability": cap_dict,
            "diagnostics": list(assembled.diagnostics),
            "reasoning_extract_mode": assembled.reasoning_extract_mode,
            "effective_reasoning_field": assembled.effective_reasoning_field,
            "request_body": assembled.body,
        }

    def chat(self, slot: str = DEFAULT_CHAT_SLOT) -> RoutedChatClient:
        """获取绑定到指定对话槽位的强类型 ChatClient。"""
        return RoutedChatClient(self, slot, is_slot=True)

    def chat_by_model(self, model_id: str) -> RoutedChatClient:
        """直接按 ModelSpec.id 获取 ChatClient（常用于协议桥接或定向调用）。"""
        return RoutedChatClient(self, model_id, is_slot=False)

    def decision(self, slot: str = DEFAULT_DECISION_SLOT) -> RoutedDecisionClient:
        """获取绑定到指定决策槽位的强类型 DecisionClient（System 1）。"""
        return RoutedDecisionClient(self, slot)

    def embedding(self, slot: str = DEFAULT_EMBEDDING_SLOT) -> RoutedEmbeddingClient:
        """获取绑定到指定向量槽位的强类型 EmbeddingClient。"""
        return RoutedEmbeddingClient(self, slot)

    def rerank(self, slot: str = DEFAULT_RERANK_SLOT) -> RoutedRerankClient:
        """获取绑定到指定精排槽位的强类型 RerankClient。"""
        return RoutedRerankClient(self, slot)

    async def _ping_pair(
        self,
        provider: ProviderConfig,
        model: ModelSpec,
        *,
        timeout_sec: float | None = None,
    ) -> PingResult:
        """对指定 Provider 与 ModelSpec 执行 `/models` 只读探活（Fail-Open）。"""
        if model.api == "noop":
            return PingResult(ok=False, model=model.model_name, error_code="MODEL_NOOP")
        base = provider.base_url.rstrip("/")
        preset = self.preset_registry.detect(provider)
        explicit = model.compat.get("models_endpoint_path") or preset.models_endpoint_path
        if explicit:
            path = str(explicit)
            if not path.startswith("/"):
                path = f"/{path}"
        else:
            path = "/models" if base.endswith("/v1") else "/v1/models"
        url = f"{base}{path}"
        extra_ping_headers: dict[str, str] = {}
        if model.api == "anthropic-messages" and not any(
            k.lower() == "anthropic-version" for k in provider.default_headers
        ):
            extra_ping_headers["anthropic-version"] = "2023-06-01"
        headers = build_request_headers(provider, extra=extra_ping_headers or None)
        params = provider.auth.build_query_params()
        if (preset.id == "azure" or "openai.azure.com" in base.lower()) and "api-version" not in params:
            api_ver = str(provider.extra_options.get("api_version") or preset.api_version_default or "2024-10-21")
            if api_ver:
                params["api-version"] = api_ver
        eff_timeout = max(0.2, float(timeout_sec)) if timeout_sec is not None else (provider.timeout_ms / 1000.0)
        started = time.monotonic()
        try:
            async with self._borrow_http_client(provider) as client:
                resp = await client.get(url, headers=headers, params=params, timeout=eff_timeout)
        except httpx.TimeoutException:
            return PingResult(
                ok=False,
                model=model.model_name,
                latency_ms=int((time.monotonic() - started) * 1000),
                error_code="PING_TIMEOUT",
            )
        except httpx.HTTPError:
            return PingResult(
                ok=False,
                model=model.model_name,
                latency_ms=int((time.monotonic() - started) * 1000),
                error_code="PING_NETWORK_ERROR",
            )

        latency_ms = int((time.monotonic() - started) * 1000)
        if resp.status_code != 200:
            return PingResult(
                ok=False,
                model=model.model_name,
                latency_ms=latency_ms,
                error_code=f"PING_HTTP_{resp.status_code}",
            )
        try:
            payload = resp.json()
        except ValueError:
            return PingResult(
                ok=False,
                model=model.model_name,
                latency_ms=latency_ms,
                error_code="PING_INVALID_RESPONSE",
            )

        raw_data = payload.get("data") if isinstance(payload, Mapping) else None
        raw_gemini_models = payload.get("models") if isinstance(payload, Mapping) else None
        models_list: list[str] = []
        if isinstance(raw_data, list):
            for item in raw_data:
                if isinstance(item, Mapping) and item.get("id"):
                    models_list.append(str(item["id"]))
        elif isinstance(raw_gemini_models, list):
            for item in raw_gemini_models:
                if isinstance(item, Mapping) and item.get("name"):
                    raw_name = str(item["name"])
                    if raw_name.startswith("models/"):
                        raw_name = raw_name[len("models/") :]
                    if raw_name:
                        models_list.append(raw_name)
        models_tuple = tuple(models_list)
        return PingResult(
            ok=True,
            model=model.model_name,
            models=models_tuple,
            model_available=model.model_name in models_tuple,
            latency_ms=latency_ms,
        )

    async def ping(
        self,
        target: str = DEFAULT_CHAT_SLOT,
        *,
        is_slot: bool | None = None,
        timeout_sec: float | None = None,
    ) -> PingResult:
        """探测指定槽位主模型或 model_id 的 `/models` 可用性（遵循 override_slot，Fail-Open，绝不泄露凭据）。"""
        overrides = self._slot_overrides.get()
        use_slot = self._should_use_slot(target, is_slot=is_slot)
        if not use_slot:
            model_obj = self._config.models.get(target)
            if model_obj is None or model_obj.provider not in self._config.providers:
                return PingResult(ok=False, error_code="MODEL_NOT_FOUND")
            provider = self._config.providers[model_obj.provider]
            return await self._ping_pair(provider, model_obj, timeout_sec=timeout_sec)

        if overrides and target in overrides:
            model_id = overrides[target]
            model_obj = self._config.models.get(model_id)
            if model_obj is None or model_obj.provider not in self._config.providers:
                return PingResult(ok=False, error_code="MODEL_NOT_FOUND")
            provider = self._config.providers[model_obj.provider]
            return await self._ping_pair(provider, model_obj, timeout_sec=timeout_sec)
        binding = self._config.slots.get(target)
        if binding is None:
            return PingResult(ok=False, error_code="SLOT_NOT_FOUND")
        try:
            provider, model = self._resolve_model_pair(binding.primary, binding.kind)
        except ModelNotFoundError:
            return PingResult(ok=False, error_code="MODEL_NOT_FOUND")
        return await self._ping_pair(provider, model, timeout_sec=timeout_sec)

    async def reload(self, config: LlmKitConfig) -> None:
        """原子替换生效配置快照并回收或延迟退役失效连接池。"""
        to_close_now: list[httpx.AsyncClient] = []
        to_schedule: list[tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = []
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        with self._pool_lock:
            old_providers = self._config.providers
            self._config = config
            stale_ids = [
                pid
                for pid, p in old_providers.items()
                if pid not in config.providers or config.providers[pid] != p
            ]
            for pid in stale_ids:
                client = self._owned_clients.pop(pid, None)
                if client is not None and not client.is_closed:
                    cid = id(client)
                    if self._inflight_counts.get(cid, 0) > 0:
                        # 仍有在途流式或长耗时请求，先挂入退役池等待最后一个借用退出后关闭
                        self._retired_clients[cid] = client
                    else:
                        to_close_now.append(client)
            if self._loop_isolated_clients and self._loop_clients:
                to_close_now.extend(self._collect_closed_loop_clients_locked())
                for lp, pool in list(self._loop_clients.items()):
                    for pid in stale_ids:
                        client = pool.pop(pid, None)
                        if client is None or (client.is_closed and id(client) not in self._client_exit_cbs):
                            continue
                        cid = id(client)
                        if self._inflight_counts.get(cid, 0) > 0:
                            self._retired_clients[cid] = client
                        elif lp is running_loop or lp.is_closed():
                            to_close_now.append(client)
                        else:
                            to_schedule.append((lp, client))

        for lp, client in to_schedule:
            if not self._schedule_loop_close(lp, client):
                to_close_now.append(client)
        for client in to_close_now:
            await self._safe_aclose_client(client)

    async def aclose_current_loop(self) -> int:
        """在当前运行中事件循环内关闭并移除本循环隔离连接池，防止短生命周期 `asyncio.run()` keep-alive 泄漏。

        说明：
        - 仅关闭当前运行循环中已空闲的客户端（仍在途请求的客户端转入 `_retired_clients`，待借用退出后自动关闭）；
        - 同时顺带清理已结束循环在 `_loop_clients` 中的残留引用，返回本次实际调用关闭的客户端数量；
        - 若在多线程各自长驻事件循环中使用可省略本调用，
          若用于一次性 `asyncio.run()` 建议退出前调用或改用 `http_client_factory`。
        """
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            return 0

        to_close_now: list[httpx.AsyncClient] = []
        with self._pool_lock:
            if self._loop_clients:
                cur_pool = self._loop_clients.pop(running_loop, {})
                for client in cur_pool.values():
                    cid = id(client)
                    if client.is_closed and cid not in self._client_exit_cbs:
                        continue
                    if self._inflight_counts.get(cid, 0) > 0:
                        self._retired_clients[cid] = client
                    else:
                        to_close_now.append(client)
                to_close_now.extend(self._collect_closed_loop_clients_locked())

        for client in to_close_now:
            await self._safe_aclose_client(client)
        return len(to_close_now)

    async def aclose(self) -> None:
        """停止热更新监听并关闭所有内部托管的连接池（含当前循环、其他活跃循环及已结束循环）。"""
        if callable(self._unwatch):
            self._unwatch()
            self._unwatch = None

        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        to_close_now: list[httpx.AsyncClient] = []
        to_schedule: list[tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = []

        with self._pool_lock:
            to_close_now.extend(self._owned_clients.values())
            self._owned_clients.clear()
            if self._loop_clients:
                if running_loop is not None:
                    cur_pool = self._loop_clients.pop(running_loop, {})
                    to_close_now.extend(cur_pool.values())
                to_close_now.extend(self._collect_closed_loop_clients_locked())
                for lp in list(self._loop_clients.keys()):
                    other_pool = self._loop_clients.pop(lp, {})
                    for client in other_pool.values():
                        if client.is_closed and id(client) not in self._client_exit_cbs:
                            continue
                        to_schedule.append((lp, client))
            to_close_now.extend(self._retired_clients.values())
            self._retired_clients.clear()
            self._inflight_counts.clear()

        for lp, client in to_schedule:
            if not self._schedule_loop_close(lp, client):
                to_close_now.append(client)
        for client in to_close_now:
            await self._safe_aclose_client(client)

    async def __aenter__(self) -> LlmRouter:
        """支持 `async with LlmRouter(...) as router:` 自动资源回收。"""
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()
