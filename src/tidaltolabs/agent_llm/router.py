"""统一模型路由门面 `LlmRouter`，支持热重载、降级链与四类强类型客户端。"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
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
    AssembledRequest,
    RegistryBundle,
    RequestTransformRegistry,
    resolve_registry_bundle,
)
from tidaltolabs.agent_llm.assembly import (
    assemble_chat_request as _assemble_chat_request,
)
from tidaltolabs.agent_llm.capabilities import ModelCapabilityRegistry, ResolvedCapability
from tidaltolabs.agent_llm.config import ConfigSource, load_config_file, parse_config_dict
from tidaltolabs.agent_llm.errors import LlmError, ModelNotFoundError, SlotNotFoundError
from tidaltolabs.agent_llm.handoff import HandoffPolicy
from tidaltolabs.agent_llm.pool import HttpClientFactory, HttpClientPool
from tidaltolabs.agent_llm.presets import ProviderPresetRegistry
from tidaltolabs.agent_llm.retry import RetryPolicy
from tidaltolabs.agent_llm.routed_clients import (
    RoutedChatClient,
    RoutedDecisionClient,
    RoutedEmbeddingClient,
    RoutedRerankClient,
)
from tidaltolabs.agent_llm.types import (
    ChatOptions,
    LlmContentBlock,
    LlmKitConfig,
    LlmMessage,
    ModelKind,
    ModelSpec,
    PingResult,
    ProviderConfig,
    SlotBinding,
)

DEFAULT_CHAT_SLOT = "chat.main"
DEFAULT_DECISION_SLOT = "decision.default"
DEFAULT_EMBEDDING_SLOT = "embedding.default"
DEFAULT_RERANK_SLOT = "rerank.default"


@dataclass(frozen=True, kw_only=True)
class RouterOptions:
    """`LlmRouter` 可选构造参数聚合对象，避免多个工厂方法重复声明长参数列表。"""

    wire_registry: WireApiRegistry | None = None
    capability_registry: ModelCapabilityRegistry | None = None
    preset_registry: ProviderPresetRegistry | None = None
    transform_registry: RequestTransformRegistry | None = None
    http_client: httpx.AsyncClient | None = None
    http_client_factory: HttpClientFactory | None = None
    loop_isolated_clients: bool = False
    retry_policy: RetryPolicy | None = None
    sleep_fn: Callable[[float], Awaitable[Any]] | None = None


def _resolve_router_options(
    options: RouterOptions | None,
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
) -> RouterOptions:
    """合并 `RouterOptions` 与向后兼容关键字参数。"""
    base = options or RouterOptions()
    return RouterOptions(
        wire_registry=wire_registry if wire_registry is not None else base.wire_registry,
        capability_registry=capability_registry if capability_registry is not None else base.capability_registry,
        preset_registry=preset_registry if preset_registry is not None else base.preset_registry,
        transform_registry=transform_registry if transform_registry is not None else base.transform_registry,
        http_client=http_client if http_client is not None else base.http_client,
        http_client_factory=http_client_factory if http_client_factory is not None else base.http_client_factory,
        loop_isolated_clients=loop_isolated_clients or base.loop_isolated_clients,
        retry_policy=retry_policy if retry_policy is not None else base.retry_policy,
        sleep_fn=sleep_fn if sleep_fn is not None else base.sleep_fn,
    )


def _lookup_model_pair(
    cfg: LlmKitConfig,
    model_id: str,
    *,
    expected_kind: ModelKind | None = None,
) -> tuple[ProviderConfig, ModelSpec]:
    """统一校验模型存在性、可选类别及关联供应商存在性。"""
    model = cfg.models.get(model_id)
    if model is None or (expected_kind is not None and model.kind != expected_kind):
        raise ModelNotFoundError(model_id)
    provider = cfg.providers.get(model.provider)
    if provider is None:
        raise ModelNotFoundError(model_id)
    return provider, model


def _resolve_is_slot(
    cfg: LlmKitConfig,
    overrides: Mapping[str, str] | None,
    target: str,
    *,
    is_slot: bool | None,
) -> bool:
    """统一目标解析优先级：显式 is_slot > override_slot > slot > model（均未命中默认按槽位查失）。"""
    if is_slot is not None:
        return is_slot
    if (overrides and target in overrides) or (target in cfg.slots):
        return True
    if target in cfg.models:
        return False
    return True


def _build_default_wire_registry(registries: RegistryBundle) -> WireApiRegistry:
    wire_registry = WireApiRegistry()
    wire_registry.register_chat("openai-completions", OpenAiCompletionsAdapter(registries=registries))
    wire_registry.register_chat("openai-responses", OpenAiResponsesAdapter(registries=registries))
    wire_registry.register_chat("anthropic-messages", AnthropicMessagesAdapter(registries=registries))
    wire_registry.register_chat("google-genai", GoogleGenAiAdapter(registries=registries))
    return wire_registry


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
        options: RouterOptions | None = None,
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
        opts = _resolve_router_options(
            options,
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
        self._config = config
        self._registries = resolve_registry_bundle(
            capability_registry=opts.capability_registry,
            preset_registry=opts.preset_registry,
            transform_registry=opts.transform_registry,
        )
        self.capability_registry = self._registries.capability_registry
        self.preset_registry = self._registries.preset_registry
        self.transform_registry = self._registries.transform_registry
        if opts.wire_registry is None:
            self.wire_registry = _build_default_wire_registry(self._registries)
        else:
            self.wire_registry = opts.wire_registry.with_synced_registries(
                capability_registry=opts.capability_registry,
                preset_registry=opts.preset_registry,
                transform_registry=opts.transform_registry,
            )
        self.retry_policy = opts.retry_policy or RetryPolicy()
        self._sleep_fn = opts.sleep_fn
        self._pool = HttpClientPool(
            get_provider=lambda pid: self._config.providers.get(pid),
            http_client=opts.http_client,
            http_client_factory=opts.http_client_factory,
            loop_isolated_clients=opts.loop_isolated_clients,
        )
        self._unwatch: Any = None
        self._slot_overrides: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
            "agent_llm_slot_overrides",
            default=None,
        )

    # 以下私有转发属性与方法仅供存量测试兼容访问内部连接池状态，请勿作为公开 API 依赖。
    @property
    def _owned_clients(self) -> dict[str, httpx.AsyncClient]:
        return self._pool._owned_clients

    @property
    def _loop_clients(self) -> Any:
        return self._pool._loop_clients

    @property
    def _client_exit_cbs(self) -> dict[int, Callable[[], Awaitable[None]]]:
        return self._pool._client_exit_cbs

    @property
    def _retired_clients(self) -> dict[int, Any]:
        return self._pool._retired_clients

    def _get_http_client(self, provider: ProviderConfig) -> httpx.AsyncClient:
        return self._pool.get_client(provider)

    def _schedule_loop_close(self, lp: asyncio.AbstractEventLoop, client: httpx.AsyncClient) -> bool:
        return self._pool.schedule_loop_close(lp, client)

    @contextlib.asynccontextmanager
    async def _borrow_http_client(self, provider: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
        async with self._pool.borrow(provider) as client:
            yield client

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        environ: Mapping[str, str] | None = None,
        options: RouterOptions | None = None,
        **kwargs: Any,
    ) -> LlmRouter:
        """从配置字典快速构造路由器实例。"""
        return cls(parse_config_dict(raw, environ=environ), options=options, **kwargs)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        environ: Mapping[str, str] | None = None,
        options: RouterOptions | None = None,
        **kwargs: Any,
    ) -> LlmRouter:
        """从本地 YAML 或 JSON 配置文件同步构造路由器实例。"""
        return cls(load_config_file(path, environ=environ), options=options, **kwargs)

    @classmethod
    async def from_source(
        cls,
        source: ConfigSource,
        *,
        watch: bool = False,
        options: RouterOptions | None = None,
        **kwargs: Any,
    ) -> LlmRouter:
        """从 ConfigSource 加载并可选开启后台热更新监听。"""
        router = cls(await source.load(), options=options, **kwargs)
        if watch:
            router._unwatch = source.watch(router.reload)
        return router

    @property
    def config(self) -> LlmKitConfig:
        """返回当前生效的不可变配置快照。"""
        return self._config

    def _resolve_model_pair(self, model_id: str, expected_kind: ModelKind) -> tuple[ProviderConfig, ModelSpec]:
        return _lookup_model_pair(self._config, model_id, expected_kind=expected_kind)

    def _resolve_chain(
        self,
        target: str,
        *,
        expected_kind: ModelKind,
        is_slot: bool,
    ) -> tuple[list[tuple[ProviderConfig, ModelSpec]], bool]:
        cfg = self._config
        if not is_slot:
            return [_lookup_model_pair(cfg, target, expected_kind=expected_kind)], False

        binding: SlotBinding | None = cfg.slots.get(target)
        overrides = self._slot_overrides.get()
        if overrides and target in overrides:
            pair = _lookup_model_pair(cfg, overrides[target], expected_kind=expected_kind)
            return [pair], (binding.fail_open if binding is not None else False)

        if binding is None or binding.kind != expected_kind:
            raise SlotNotFoundError(target, expected_kind)
        chain = [
            _lookup_model_pair(cfg, mid, expected_kind=expected_kind)
            for mid in (binding.primary, *binding.fallbacks)
        ]
        return chain, binding.fail_open

    def list_models(self, *, kind: ModelKind | None = None) -> list[ModelSpec]:
        """列出当前已注册的模型目录（可选按 ModelKind 过滤，供控制台或桌面端选择器使用）。"""
        if kind is not None:
            return [m for m in self._config.models.values() if m.kind == kind]
        return list(self._config.models.values())

    def list_slots(self, *, kind: ModelKind | None = None) -> dict[str, SlotBinding]:
        """列出当前逻辑槽位映射（可选按 ModelKind 过滤）。"""
        slots = self._config.slots
        return dict(slots) if kind is None else {k: v for k, v in slots.items() if v.kind == kind}

    def switch_slot(
        self,
        slot: str,
        primary: str,
        *,
        fallbacks: Sequence[str] | None = None,
        fail_open: bool | None = None,
    ) -> SlotBinding:
        """原子切换逻辑槽位的首选模型及降级链（服务端统控与桌面端本地切换共用）。"""
        with self._pool.lock:
            cfg = self._config
            _, target_model = _lookup_model_pair(cfg, primary)
            existing = cfg.slots.get(slot)
            expected_kind = existing.kind if existing is not None else target_model.kind
            if target_model.kind != expected_kind:
                raise ModelNotFoundError(primary)

            eff_fallbacks = tuple(fallbacks) if fallbacks is not None else (existing.fallbacks if existing else ())
            for fb_id in eff_fallbacks:
                _lookup_model_pair(cfg, fb_id, expected_kind=expected_kind)

            eff_fail_open = fail_open if fail_open is not None else (existing.fail_open if existing else False)
            new_binding = SlotBinding(
                slot=slot,
                kind=expected_kind,
                primary=primary,
                fallbacks=eff_fallbacks,
                fail_open=eff_fail_open,
            )
            new_slots = dict(cfg.slots)
            new_slots[slot] = new_binding
            self._config = LlmKitConfig(providers=cfg.providers, models=cfg.models, slots=new_slots)
            return new_binding

    @contextlib.contextmanager
    def override_slot(self, slot: str, model_id: str) -> Iterator[None]:
        """在当前协程上下文内临时覆盖指定槽位的目标模型，并发请求互不干扰。"""
        cfg = self._config
        _, model = _lookup_model_pair(cfg, model_id)
        existing = cfg.slots.get(slot)
        if existing is not None and model.kind != existing.kind:
            raise ModelNotFoundError(model_id)
        current = dict(self._slot_overrides.get() or {})
        current[slot] = model_id
        token = self._slot_overrides.set(current)
        try:
            yield
        finally:
            self._slot_overrides.reset(token)

    def _resolve_target_pair(self, target: str, *, is_slot: bool | None) -> tuple[ProviderConfig, ModelSpec, bool]:
        """解析目标模型或槽位对应的 ProviderConfig、ModelSpec 及最终 is_slot 判定。"""
        cfg = self._config
        overrides = self._slot_overrides.get()
        use_slot = _resolve_is_slot(cfg, overrides, target, is_slot=is_slot)
        if not use_slot:
            provider, model = _lookup_model_pair(cfg, target)
            return provider, model, False
        if overrides and target in overrides:
            binding = cfg.slots.get(target)
            expected_kind = binding.kind if binding is not None else None
            provider, model = _lookup_model_pair(cfg, overrides[target], expected_kind=expected_kind)
            return provider, model, True
        binding = cfg.slots.get(target)
        if binding is None:
            raise SlotNotFoundError(target)
        provider, model = _lookup_model_pair(cfg, binding.primary, expected_kind=binding.kind)
        return provider, model, True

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
        handoff_policy: HandoffPolicy | None = None,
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
            registries=self._registries,
            wire_registry=self.wire_registry,
            handoff_policy=handoff_policy,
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
            registries=self._registries,
            wire_registry=self.wire_registry,
        )
        cap = assembled.resolved_capability
        cap_dict: dict[str, Any] | None = None
        if cap is not None:
            cap_dict = dataclasses.asdict(cap)
            cap_dict["input_modalities"] = sorted(cap.input_modalities)
            for list_key in ("known_defects", "matched", "transform_names"):
                cap_dict[list_key] = list(cap_dict[list_key])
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

        def _fail(code: str) -> PingResult:
            return PingResult(
                ok=False, model=model.model_name, latency_ms=int((time.monotonic() - started) * 1000), error_code=code
            )

        try:
            async with self._borrow_http_client(provider) as client:
                resp = await client.get(url, headers=headers, params=params, timeout=eff_timeout)
        except LlmError as exc:
            if exc.error_code == "ROUTER_CLOSED":
                return _fail("ROUTER_CLOSED")
            raise
        except httpx.TimeoutException:
            return _fail("PING_TIMEOUT")
        except httpx.HTTPError:
            return _fail("PING_NETWORK_ERROR")

        latency_ms = int((time.monotonic() - started) * 1000)
        if resp.status_code != 200:
            return _fail(f"PING_HTTP_{resp.status_code}")
        try:
            payload = resp.json()
        except ValueError:
            return _fail("PING_INVALID_RESPONSE")

        raw_data = payload.get("data") if isinstance(payload, Mapping) else None
        raw_gemini_models = payload.get("models") if isinstance(payload, Mapping) else None
        models_list: list[str] = []
        if isinstance(raw_data, list):
            models_list = [str(it["id"]) for it in raw_data if isinstance(it, Mapping) and it.get("id")]
        elif isinstance(raw_gemini_models, list):
            models_list = [
                n for it in raw_gemini_models
                if isinstance(it, Mapping) and it.get("name")
                and (n := str(it["name"]).removeprefix("models/"))
            ]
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
        try:
            provider, model, _ = self._resolve_target_pair(target, is_slot=is_slot)
        except SlotNotFoundError:
            return PingResult(ok=False, error_code="SLOT_NOT_FOUND")
        except ModelNotFoundError:
            return PingResult(ok=False, error_code="MODEL_NOT_FOUND")
        return await self._ping_pair(provider, model, timeout_sec=timeout_sec)

    async def reload(self, config: LlmKitConfig) -> None:
        """原子替换生效配置快照并回收或延迟退役失效连接池。"""
        old_providers = self._config.providers

        def _swap() -> None:
            self._config = config

        await self._pool.reload_providers(old_providers, config.providers, _swap)

    async def aclose_current_loop(self) -> int:
        """在当前运行中事件循环内关闭并移除本循环隔离连接池，防止短生命周期 `asyncio.run()` keep-alive 泄漏。"""
        return await self._pool.aclose_current_loop()

    async def aclose(self) -> None:
        """停止热更新监听并关闭所有内部托管的连接池（含当前循环、其他活跃循环及已结束循环）。"""
        if callable(self._unwatch):
            self._unwatch()
            self._unwatch = None
        await self._pool.aclose()

    async def __aenter__(self) -> LlmRouter:
        """支持 `async with LlmRouter(...) as router:` 自动资源回收。"""
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()


__all__ = [
    "DEFAULT_CHAT_SLOT", "DEFAULT_DECISION_SLOT", "DEFAULT_EMBEDDING_SLOT", "DEFAULT_RERANK_SLOT",
    "HttpClientFactory", "LlmRouter", "RoutedChatClient", "RoutedDecisionClient",
    "RoutedEmbeddingClient", "RoutedRerankClient", "RouterOptions",
]
