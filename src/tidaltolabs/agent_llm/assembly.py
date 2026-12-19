"""统一五步装配管线、分级参数治理、微钩子转换与可插拔协议分发。"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from tidaltolabs.agent_llm.adapters.base import build_request_headers
from tidaltolabs.agent_llm.capabilities import (
    DEFAULT_CAPABILITY_REGISTRY,
    ModelCapabilityRegistry,
    ResolvedCapability,
    strip_thinking_keys,
)
from tidaltolabs.agent_llm.errors import LlmError, UnsupportedWireApiError
from tidaltolabs.agent_llm.handoff import (
    DEFAULT_HANDOFF_POLICY,
    HandoffPolicy,
    _normalize_messages_single_pass,
)
from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY, ProviderPreset, ProviderPresetRegistry
from tidaltolabs.agent_llm.types import (
    ChatOptions,
    LlmMessage,
    ModelSpec,
    ProviderConfig,
    UnsupportedParamPolicy,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class TransformContext:
    """微钩子与装配管线共享的只读上下文。"""

    provider: ProviderConfig
    model: ModelSpec
    preset: ProviderPreset
    resolved: ResolvedCapability
    options: ChatOptions
    stream: bool
    api: str
    policy: UnsupportedParamPolicy
    handoff_policy: HandoffPolicy = DEFAULT_HANDOFF_POLICY


@dataclass(frozen=True, kw_only=True)
class AssembledRequest:
    """干跑组装及真实发包共用的标准化请求结果。"""

    api: str
    preset: str
    url: str
    headers: dict[str, str]
    params: dict[str, str]
    body: dict[str, Any]
    matched_rules: tuple[str, ...]
    diagnostics: tuple[str, ...] = ()
    resolved_capability: ResolvedCapability | None = None
    reasoning_extract_mode: str = "auto"
    effective_reasoning_field: str = "both"

    def __post_init__(self) -> None:
        object.__setattr__(self, "headers", dict(self.headers))
        object.__setattr__(self, "params", dict(self.params))
        object.__setattr__(self, "body", dict(self.body))
        object.__setattr__(self, "matched_rules", tuple(self.matched_rules))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))


class RequestTransform(Protocol):
    """结构化请求微钩子接口（面向 5% 无法纯数据表达的厂商/网关特例）。"""

    def __call__(
        self,
        ctx: TransformContext,
        url: str,
        headers: dict[str, str],
        params: dict[str, str],
        body: dict[str, Any],
        diagnostics: list[str],
    ) -> str: ...


def _kimi_named_tool_choice_transform(
    ctx: TransformContext,
    url: str,
    headers: dict[str, str],
    params: dict[str, str],
    body: dict[str, Any],
    diagnostics: list[str],
) -> str:
    """Kimi 思考态下指定工具 tool_choice 会触发 400，改写为仅保留目标工具 + tool_choice='required'。"""
    del headers, params
    if ctx.api != "openai-completions":
        return url
    tc = body.get("tool_choice")
    tools = body.get("tools")
    if not isinstance(tc, Mapping) or not isinstance(tools, list):
        return url

    thinking_off = (
        ctx.options.enable_thinking is False
        or str(body.get("reasoning_effort") or "").lower() == "none"
        or (isinstance(body.get("thinking"), Mapping) and body["thinking"].get("type") == "disabled")
    )
    always_on = "thinking_always_on" in ctx.resolved.known_defects
    thinking_on = always_on or (
        not thinking_off
        and (ctx.options.enable_thinking is True or "thinking" in body or bool(ctx.options.reasoning_effort))
    )
    if not thinking_on:
        return url

    fn_meta = tc.get("function")
    target_name = fn_meta.get("name") if isinstance(fn_meta, Mapping) else None
    if not isinstance(target_name, str) or not target_name:
        return url

    filtered = [
        t
        for t in tools
        if isinstance(t, Mapping)
        and isinstance(t.get("function"), Mapping)
        and t["function"].get("name") == target_name
    ]
    if filtered:
        body["tools"] = filtered
        body["tool_choice"] = "required"
        diagnostics.append(f"rewrote_kimi_named_tool_choice:{target_name}->required")
    return url


def _glm_disable_thinking_fallback_transform(
    ctx: TransformContext,
    url: str,
    headers: dict[str, str],
    params: dict[str, str],
    body: dict[str, Any],
    diagnostics: list[str],
) -> str:
    """对不支持关闭思考的 GLM 型号，在 enable_thinking=False 时回落至 low 推理档防报错。"""
    del headers, params
    if ctx.api != "openai-completions" or ctx.resolved.thinking_toggle != "zai":
        return url
    if "thinking_cannot_disable" not in ctx.resolved.known_defects:
        return url
    if ctx.options.enable_thinking is False:
        body["thinking"] = {"type": "enabled"}
        body["reasoning_effort"] = body.get("reasoning_effort") or "low"
        diagnostics.append("glm_thinking_cannot_disable:fallback_to_low")
    return url


def _azure_deployment_url_transform(
    ctx: TransformContext,
    url: str,
    headers: dict[str, str],
    params: dict[str, str],
    body: dict[str, Any],
    diagnostics: list[str],
) -> str:
    """将 Azure OpenAI base_url 组装为标准 deployments 路由并注入 api-version。"""
    del body
    if ctx.preset.id != "azure":
        return url
    base = ctx.provider.base_url.rstrip("/")
    api_ver = str(ctx.provider.extra_options.get("api_version") or ctx.preset.api_version_default or "2024-10-21")
    params.setdefault("api-version", api_ver)
    if ctx.provider.auth.type == "header" and ctx.provider.auth.token:
        headers.setdefault("api-key", ctx.provider.auth.token)
    if "/openai/deployments/" in base or ctx.model.compat.get("endpoint_path"):
        return url
    deployment = str(ctx.model.compat.get("azure_deployment") or ctx.model.model_name)
    if ctx.api == "openai-responses":
        diagnostics.append(f"azure_responses_deployment:{deployment}")
        return f"{base}/openai/deployments/{deployment}/responses"
    if ctx.api == "openai-completions":
        diagnostics.append(f"azure_chat_deployment:{deployment}")
        return f"{base}/openai/deployments/{deployment}/chat/completions"
    return url


class RequestTransformRegistry:
    """纯函数请求微钩子注册表，支持按名称挂载与扩展。"""

    def __init__(self) -> None:
        self._transforms: dict[str, RequestTransform] = {
            "kimi_named_tool_choice": _kimi_named_tool_choice_transform,
            "glm_disable_thinking_fallback": _glm_disable_thinking_fallback_transform,
            "azure_deployment_url": _azure_deployment_url_transform,
        }

    def register(self, name: str, transform: RequestTransform) -> None:
        """注册或覆盖指定名称的微钩子。"""
        self._transforms[name] = transform

    def get(self, name: str) -> RequestTransform | None:
        """获取指定微钩子；未找到返回 None。"""
        return self._transforms.get(name)


DEFAULT_TRANSFORM_REGISTRY = RequestTransformRegistry()


@dataclass(frozen=True, kw_only=True)
class RegistryBundle:
    """聚合能力、预设与微钩子三套注册表，收敛适配器与路由器间的透传样板。"""

    capability_registry: ModelCapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY
    preset_registry: ProviderPresetRegistry = DEFAULT_PRESET_REGISTRY
    transform_registry: RequestTransformRegistry = DEFAULT_TRANSFORM_REGISTRY


def resolve_registry_bundle(
    registries: RegistryBundle | None = None,
    *,
    capability_registry: ModelCapabilityRegistry | None = None,
    preset_registry: ProviderPresetRegistry | None = None,
    transform_registry: RequestTransformRegistry | None = None,
) -> RegistryBundle:
    """合并 RegistryBundle 与可选单表覆盖参数，生成统一不可变注册表包。"""
    base = registries or RegistryBundle()
    return RegistryBundle(
        capability_registry=capability_registry or base.capability_registry,
        preset_registry=preset_registry or base.preset_registry,
        transform_registry=transform_registry or base.transform_registry,
    )


def record_diagnostic(policy: UnsupportedParamPolicy, diagnostics: list[str], code: str, detail: str) -> None:
    """按分级策略记录不受支持参数的告警/丢弃诊断，或在 raise 策略下直接抛错。"""
    if policy == "raise":
        raise LlmError("UNSUPPORTED_PARAM", detail, status_code=400, retryable=False)
    diagnostics.append(code)
    if policy == "warn":
        logger.warning("[agent-llm] %s (%s)", detail, code)
    else:
        logger.debug("[agent-llm] %s (%s)", detail, code)


def strip_cache_control_from_messages(msgs: list[dict[str, Any]]) -> None:
    """从 OpenAI 兼容消息列表中剔除 Anthropic 专有的 cache_control 字段。"""
    for msg in msgs:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    part.pop("cache_control", None)


def clamp_temperature(
    raw_temp: float | None,
    resolved: ResolvedCapability,
    policy: UnsupportedParamPolicy,
    diagnostics: list[str],
) -> float | None:
    """按模型声明的 `[min_temperature, max_temperature]` 钳制或拒绝温度参数。"""
    if raw_temp is None:
        return None
    val = float(raw_temp)
    min_t = resolved.compat.get("min_temperature")
    max_t = resolved.compat.get("max_temperature")
    if isinstance(min_t, (int, float)) and val < float(min_t):
        record_diagnostic(
            policy,
            diagnostics,
            f"clamped_min_temperature:{val}->{min_t}",
            f"模型最小温度下界为 {min_t}，已拒绝或钳制 temperature={val}",
        )
        return float(min_t)
    if isinstance(max_t, (int, float)) and val > float(max_t):
        record_diagnostic(
            policy,
            diagnostics,
            f"clamped_max_temperature:{val}->{max_t}",
            f"模型最大温度上界为 {max_t}，已拒绝或钳制 temperature={val}",
        )
        return float(max_t)
    return val


def unwrap_reasoning_effort(val: Any) -> str | None:
    """归一化非空字符串形态的 reasoning_effort。"""
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def effective_max_tokens(ctx: TransformContext) -> int:
    """按 chat options > resolved 能力表上限 > model 声明 > 保守默认值 16384 顺序计算最终输出 token 上限。"""
    return int(ctx.options.max_tokens or ctx.resolved.max_output_tokens or ctx.model.max_output_tokens or 16_384)


def default_endpoint_for_path(provider: ProviderConfig, model: ModelSpec, default_path: str) -> str:
    """优先采用 `model.compat.endpoint_path` 覆盖，否则拼接默认端点路径。"""
    base = provider.base_url.rstrip("/")
    explicit_path = model.compat.get("endpoint_path")
    path = str(explicit_path) if explicit_path else default_path
    if not path.startswith("/"):
        path = f"/{path}"
    return f"{base}{path}"


def merge_extra_params(
    ctx: TransformContext,
    body: dict[str, Any],
    *,
    strip_thinking: bool,
    nested_keys: Sequence[str] = (),
) -> None:
    """合并 `options.extra_params` 至请求体，必要时剔除冲突思考键并浅合并指定嵌套映射。"""
    if not ctx.options.extra_params:
        return
    extra = dict(ctx.options.extra_params)
    if strip_thinking and bool(ctx.resolved.compat.get("strip_conflicting_thinking_keys", True)):
        extra = strip_thinking_keys(extra, source=f"model:{ctx.model.id}")
    for key in nested_keys:
        if key not in extra:
            continue
        extra_val = extra.pop(key, None)
        if isinstance(extra_val, Mapping) and isinstance(body.get(key), dict):
            body[key] = {**body[key], **dict(extra_val)}
        elif extra_val is not None:
            body[key] = extra_val
    body.update(extra)


def prepare_messages_for_target(
    messages: Sequence[LlmMessage | Any],
    *,
    target_model: str,
    target_api: str,
    resolved_cap: ResolvedCapability,
    diagnostics: list[str] | None = None,
    handoff_policy: HandoffPolicy | None = None,
) -> list[LlmMessage]:
    """针对目标模型与协议单趟执行切模清洗、同模型签名保真、模态降级与 tool_call_id 归一化。"""
    return _normalize_messages_single_pass(
        messages,
        target_model=target_model,
        target_api=target_api,
        supported_modalities=resolved_cap.input_modalities,
        unsupported_modality_policy="degrade_to_text",
        normalize_tool_call_ids=True,
        handoff_policy=handoff_policy,
        strict_target_replay=True,
        require_loop_thinking=bool(resolved_cap.compat.get("requires_reasoning_content_in_tool_loop")),
        diagnostics=diagnostics,
    )


#: 只读缓存的默认 WireApiRegistry，仅用于未显式传入 wire_registry 的装配查询（禁止原地修改）
_DEFAULT_WIRE_REGISTRY: Any | None = None


def _get_default_wire_registry() -> Any:
    """按需延迟构建并缓存只读内置 WireApiRegistry（避免 assembly <-> adapters 顶层循环导入）。"""
    global _DEFAULT_WIRE_REGISTRY
    if _DEFAULT_WIRE_REGISTRY is None:
        from tidaltolabs.agent_llm.adapters import WireApiRegistry

        _DEFAULT_WIRE_REGISTRY = WireApiRegistry()
    return _DEFAULT_WIRE_REGISTRY


def assemble_chat_request(
    *,
    provider: ProviderConfig,
    model: ModelSpec,
    messages: Sequence[LlmMessage | Any],
    tools: Sequence[dict[str, Any]] = (),
    options: ChatOptions | None = None,
    stream: bool = True,
    registries: RegistryBundle | None = None,
    capability_registry: ModelCapabilityRegistry | None = None,
    preset_registry: ProviderPresetRegistry | None = None,
    transform_registry: RequestTransformRegistry | None = None,
    wire_registry: Any | None = None,
    adapter: Any | None = None,
    handoff_policy: HandoffPolicy | None = None,
) -> AssembledRequest:
    """五步统一装配管线（通过 WireApiRegistry 动态分派至具体适配器，支持零网络干跑自证）。"""
    bundle = resolve_registry_bundle(
        registries,
        capability_registry=capability_registry,
        preset_registry=preset_registry,
        transform_registry=transform_registry,
    )
    eff_handoff = handoff_policy or DEFAULT_HANDOFF_POLICY
    opts = options or ChatOptions()

    # 1. 网关预设与四层能力叠加解析
    preset = bundle.preset_registry.detect(provider)
    resolved = bundle.capability_registry.resolve(
        model.model_name,
        provider_preset=preset.id,
        preset_compat=preset.default_compat,
        model_compat=model.compat,
        api=model.api,
        context_window_override=model.context_window,
        max_output_tokens_override=model.max_output_tokens,
    )
    raw_policy = opts.unsupported_param_policy or resolved.compat.get("unsupported_param_policy")
    policy: UnsupportedParamPolicy = raw_policy if raw_policy in ("warn", "drop", "raise") else "warn"
    diagnostics: list[str] = []

    ctx = TransformContext(
        provider=provider,
        model=model,
        preset=preset,
        resolved=resolved,
        options=opts,
        stream=stream,
        api=model.api,
        policy=policy,
        handoff_policy=eff_handoff,
    )

    # 2. 消息单趟预处理 + 跨模型签名保护
    prepared_msgs = prepare_messages_for_target(
        messages,
        target_model=model.model_name,
        target_api=model.api,
        resolved_cap=resolved,
        diagnostics=diagnostics,
        handoff_policy=eff_handoff,
    )

    # 3. 通过 WireApiRegistry 解析适配器并构造协议请求体（消除中央硬编码 if/elif）
    target_adapter = adapter
    if target_adapter is None:
        w_reg = wire_registry if wire_registry is not None else _get_default_wire_registry()
        target_adapter = w_reg.get_chat(model.api)

    build_body = getattr(target_adapter, "build_request_body", None)
    build_endpoint = getattr(target_adapter, "build_endpoint", None)
    if not callable(build_body) or not callable(build_endpoint):
        raise UnsupportedWireApiError("chat", model.api)

    body: dict[str, Any] = build_body(ctx, prepared_msgs, tools, diagnostics)

    # 4. 构造请求 URL、Headers 与 Query Params
    url: str = build_endpoint(provider, model, stream=stream)
    extra_headers_fn = getattr(target_adapter, "build_extra_headers", None)
    extra_headers: dict[str, str] = (
        dict(extra_headers_fn(provider, model, stream=stream)) if callable(extra_headers_fn) else {}
    )
    headers = build_request_headers(provider, extra=extra_headers)
    params = provider.auth.build_query_params()
    extra_params_fn = getattr(target_adapter, "build_extra_params", None)
    if callable(extra_params_fn):
        params.update(extra_params_fn(provider, model, stream=stream))

    # 5. 执行声明的纯函数微钩子
    for t_name in resolved.transform_names:
        fn = bundle.transform_registry.get(t_name)
        if fn is not None:
            url = fn(ctx, url, headers, params, body, diagnostics)

    extract_mode = str(resolved.compat.get("reasoning_extract") or "auto")
    eff_reasoning_field = resolved.reasoning_field if extract_mode == "auto" else extract_mode

    return AssembledRequest(
        api=model.api,
        preset=preset.id,
        url=url,
        headers=headers,
        params=params,
        body=body,
        matched_rules=resolved.matched,
        diagnostics=tuple(diagnostics),
        resolved_capability=resolved,
        reasoning_extract_mode=extract_mode,
        effective_reasoning_field=eff_reasoning_field,
    )
