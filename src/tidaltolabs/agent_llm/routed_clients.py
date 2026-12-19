"""绑定槽位或模型的四类强类型路由客户端（从 router.py 拆分并合并公共链路/重试逻辑）。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from tidaltolabs.agent_llm.errors import LlmError, SlotNotFoundError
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
    LlmMessage,
    ModelKind,
    ModelSpec,
    PingResult,
    ProviderConfig,
    RerankItem,
    RerankResult,
)

if TYPE_CHECKING:
    from tidaltolabs.agent_llm.router import LlmRouter

_T = TypeVar("_T")
_R = TypeVar("_R", DecisionResult, RerankResult)

_DECISION_RETRY_CODES: frozenset[str] = frozenset(
    {"DECISION_TIMEOUT", "DECISION_NETWORK_ERROR", "DECISION_UPSTREAM_ERROR"}
)
_RERANK_RETRY_CODES: frozenset[str] = frozenset({"RERANK_TIMEOUT", "RERANK_NETWORK_ERROR"})


def _is_retryable_slot_error_code(
    error_code: str,
    *,
    prefix: str,
    transient_codes: frozenset[str],
    retry_status_codes: frozenset[int],
) -> bool:
    """统一判断 DecisionResult / RerankResult 返回的 error_code 是否属于可重试瞬时故障。"""
    if error_code in transient_codes:
        return True
    if not error_code.startswith(prefix):
        return False
    suffix = error_code[len(prefix) :]
    return suffix.isascii() and suffix.isdigit() and int(suffix) in retry_status_codes


def _is_router_closed(exc: Exception) -> bool:
    return isinstance(exc, LlmError) and exc.error_code == "ROUTER_CLOSED"


async def _run_chain_with_retry(
    router: LlmRouter,
    chain: list[tuple[ProviderConfig, ModelSpec]],
    *,
    policy: RetryPolicy,
    get_adapter: Callable[[str], Any],
    call_adapter: Callable[[Any, Any, ProviderConfig, ModelSpec], Awaitable[_T]],
) -> _T:
    """在 Chat.complete 与 Embedding.embed 间共用的降级链与指数退避执行器。"""
    sleep = router._sleep_fn
    last_exc: Exception | None = None
    for idx, (provider, model) in enumerate(chain):
        adapter = get_adapter(model.api)

        async def _call_one(
            _adapter: Any = adapter,
            _provider: ProviderConfig = provider,
            _model: ModelSpec = model,
        ) -> _T:
            async with router._borrow_http_client(_provider) as client:
                return await call_adapter(_adapter, client, _provider, _model)

        try:
            return await run_with_transient_retry(_call_one, policy=policy, sleep_fn=sleep)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if _is_router_closed(exc):
                raise
            last_exc = exc
            if idx == len(chain) - 1:
                raise
    assert last_exc is not None
    raise last_exc


async def _run_failover_slot(
    router: LlmRouter,
    chain: list[tuple[ProviderConfig, ModelSpec]],
    *,
    policy: RetryPolicy,
    get_adapter: Callable[[str], Any],
    call_adapter: Callable[[Any, Any, ProviderConfig, ModelSpec], Awaitable[_R]],
    is_success: Callable[[_R, ModelSpec, int], bool],
    make_error: Callable[[str, str], _R],
    exception_code: str,
    retry_prefix: str,
    transient_codes: frozenset[str],
    default_error_code: str,
) -> _R:
    """在 Decision 与 Rerank 间共用的带重试与 ROUTER_CLOSED 透传降级执行器。"""
    sleep = router._sleep_fn or asyncio.sleep
    last_res = make_error(default_error_code, "")
    router_closed = False
    for provider, model in chain:
        adapter = get_adapter(model.api)
        for attempt in range(1, policy.max_attempts + 1):
            try:
                async with router._borrow_http_client(provider) as client:
                    res = await call_adapter(adapter, client, provider, model)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if _is_router_closed(exc):
                    last_res = make_error("ROUTER_CLOSED", model.model_name)
                    router_closed = True
                    break
                last_res = make_error(exception_code, model.model_name)
                if attempt < policy.max_attempts and is_retryable_error(exc, policy=policy):
                    await sleep(compute_backoff_delay(attempt, policy, exc=exc))
                    continue
                break
            if is_success(res, model, len(chain)):
                return res
            last_res = res
            if (
                model.api != "noop"
                and attempt < policy.max_attempts
                and _is_retryable_slot_error_code(
                    res.error_code,
                    prefix=retry_prefix,
                    transient_codes=transient_codes,
                    retry_status_codes=policy.retry_status_codes,
                )
            ):
                await sleep(compute_backoff_delay(attempt, policy))
                continue
            break
        if router_closed:
            break
    return last_res


class _RoutedClientBase:
    """四类强类型路由客户端公共基类，统一封装目标与降级链解析及探活。"""

    _expected_kind: ModelKind

    def __init__(self, router: LlmRouter, target: str, *, is_slot: bool = True) -> None:
        self._router = router
        self._target = target
        self._is_slot = is_slot

    def _resolve_chain(self) -> tuple[list[tuple[ProviderConfig, ModelSpec]], bool]:
        return self._router._resolve_chain(self._target, expected_kind=self._expected_kind, is_slot=self._is_slot)

    @property
    def model(self) -> ModelSpec:
        """返回当前目标主模型的 ModelSpec。"""
        chain, _ = self._resolve_chain()
        return chain[0][1]

    async def ping(self, *, timeout_sec: float | None = None) -> PingResult:
        """探测当前绑定槽位或模型的 `/models` 可用性（Fail-Open，绝不回传凭据）。"""
        if self._is_slot:
            return await self._router.ping(self._target, is_slot=True, timeout_sec=timeout_sec)
        provider, model = self._router._resolve_model_pair(self._target, self._expected_kind)
        return await self._router._ping_pair(provider, model, timeout_sec=timeout_sec)


class RoutedChatClient(_RoutedClientBase):
    """绑定具体槽位或模型的强类型 Chat 客户端。"""

    _expected_kind: ModelKind = "chat"

    async def stream(
        self,
        messages: Sequence[LlmMessage | Any],
        *,
        tools: Sequence[dict[str, Any]] = (),
        options: ChatOptions | None = None,
        disable_retry: bool = False,
    ) -> AsyncIterator[ChatStreamChunk]:
        """以流式方式执行对话调用，已吐字后绝不静默切换模型拼接。"""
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
                    if _is_router_closed(exc):
                        raise
                    last_exc = exc
                    if emitted_any:
                        raise
                    if attempt < policy.max_attempts and is_retryable_error(exc, policy=policy):
                        await sleep(compute_backoff_delay(attempt, policy=policy, exc=exc))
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
        """以非流式方式执行对话调用，支持指数退避与降级链切换。"""
        chain, _ = self._resolve_chain()
        policy = RetryPolicy(max_attempts=1) if disable_retry else self._router.retry_policy
        return await _run_chain_with_retry(
            self._router,
            chain,
            policy=policy,
            get_adapter=self._router.wire_registry.get_chat,
            call_adapter=lambda adapter, client, provider, model: adapter.complete(
                client=client,
                provider=provider,
                model=model,
                messages=messages,
                tools=tools,
                options=options,
            ),
        )


class RoutedDecisionClient(_RoutedClientBase):
    """绑定槽位的强类型 Decision 客户端（内置 primary -> fallback -> fail_open）。"""

    _expected_kind: ModelKind = "decision"

    def __init__(self, router: LlmRouter, slot: str) -> None:
        super().__init__(router, slot, is_slot=True)
        self._slot = slot

    @property
    def is_ready(self) -> bool:
        """判断当前决策槽位是否配置了至少一个非 noop 的可用模型。"""
        try:
            chain, _ = self._resolve_chain()
            return any(m.api != "noop" for _, m in chain)
        except Exception:
            return False

    async def decide(
        self,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, DecisionQuestion],
        *,
        min_label_mass: float | None = None,
        timeout_sec: float | None = None,
        disable_retry: bool = False,
    ) -> DecisionResult:
        """执行 System 1 决策评估，按策略完成重试、降级与 Fail-Open。"""
        try:
            chain, fail_open = self._resolve_chain()
        except SlotNotFoundError:
            return DecisionResult(ok=False, error_code="DECISION_SLOT_UNCONFIGURED")

        policy = RetryPolicy(max_attempts=1) if disable_retry else self._router.retry_policy
        last_res = await _run_failover_slot(
            self._router,
            chain,
            policy=policy,
            get_adapter=self._router.wire_registry.get_decision,
            call_adapter=lambda adapter, client, provider, model: adapter.decide(
                client=client,
                provider=provider,
                model=model,
                state=state,
                questions=questions,
                min_label_mass=min_label_mass,
                router_resolver=self._router.chat_by_model,
                timeout_sec=timeout_sec,
            ),
            is_success=lambda res, _model, _chain_len: res.ok,
            make_error=lambda code, model_name: DecisionResult(ok=False, error_code=code, model=model_name),
            exception_code="DECISION_ADAPTER_EXCEPTION",
            retry_prefix="DECISION_HTTP_",
            transient_codes=_DECISION_RETRY_CODES,
            default_error_code="DECISION_FAILED",
        )
        if last_res.ok:
            return last_res
        if not fail_open:
            raise LlmError(last_res.error_code or "DECISION_FAILED", "所有决策模型链路均执行失败")
        return last_res


class RoutedEmbeddingClient(_RoutedClientBase):
    """绑定槽位的强类型 Embedding 客户端。"""

    _expected_kind: ModelKind = "embedding"

    def __init__(self, router: LlmRouter, slot: str) -> None:
        super().__init__(router, slot, is_slot=True)
        self._slot = slot

    async def embed(
        self,
        texts: Sequence[str],
        *,
        dimensions: int | None = None,
    ) -> EmbeddingResult:
        """调用向量槽位生成文本嵌入向量，支持瞬时重试与降级链。"""
        chain, _ = self._resolve_chain()
        return await _run_chain_with_retry(
            self._router,
            chain,
            policy=self._router.retry_policy,
            get_adapter=self._router.wire_registry.get_embedding,
            call_adapter=lambda adapter, client, provider, model: adapter.embed(
                client=client,
                provider=provider,
                model=model,
                texts=texts,
                dimensions=dimensions,
            ),
        )


class RoutedRerankClient(_RoutedClientBase):
    """绑定槽位的强类型 Rerank 客户端（支持降级链与 Fail-Open 原序返回）。"""

    _expected_kind: ModelKind = "rerank"

    def __init__(self, router: LlmRouter, slot: str) -> None:
        super().__init__(router, slot, is_slot=True)
        self._slot = slot

    @staticmethod
    def _fallback_result(documents: Sequence[str], top_n: int | None, error_code: str) -> RerankResult:
        limit = len(documents) if top_n is None else max(0, min(top_n, len(documents)))
        return RerankResult(
            ok=True,
            items=tuple(RerankItem(index=i, score=0.0, document=documents[i]) for i in range(limit)),
            error_code=error_code,
            fallback_used=True,
        )

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
        disable_retry: bool = False,
    ) -> RerankResult:
        """执行重排调用，按策略完成重试、降级与 Fail-Open 原序回退。"""
        try:
            chain, fail_open = self._resolve_chain()
        except SlotNotFoundError:
            return self._fallback_result(documents, top_n, "RERANK_SLOT_UNCONFIGURED")

        policy = RetryPolicy(max_attempts=1) if disable_retry else self._router.retry_policy
        last_res = await _run_failover_slot(
            self._router,
            chain,
            policy=policy,
            get_adapter=self._router.wire_registry.get_rerank,
            call_adapter=lambda adapter, client, provider, model: adapter.rerank(
                client=client,
                provider=provider,
                model=model,
                query=query,
                documents=documents,
                top_n=top_n,
            ),
            is_success=lambda res, model, chain_len: res.ok and (
                not res.fallback_used or (model.api == "noop" and chain_len == 1)
            ),
            make_error=lambda code, model_name: RerankResult(ok=False, error_code=code, model=model_name),
            exception_code="RERANK_ADAPTER_EXCEPTION",
            retry_prefix="RERANK_HTTP_",
            transient_codes=_RERANK_RETRY_CODES,
            default_error_code="RERANK_FAILED",
        )
        if last_res.ok and (not last_res.fallback_used or (len(chain) == 1 and chain[0][1].api == "noop")):
            return last_res
        if not fail_open:
            raise LlmError(last_res.error_code or "RERANK_FAILED", "所有精排模型链路均执行失败")
        return self._fallback_result(documents, top_n, last_res.error_code)
