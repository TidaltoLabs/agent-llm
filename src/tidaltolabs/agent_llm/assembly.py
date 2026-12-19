"""统一五步装配管线、分级参数治理、微钩子转换与跨模型切模消息保护。"""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from tidaltolabs.agent_llm.adapters.base import build_request_headers
from tidaltolabs.agent_llm.capabilities import (
    DEFAULT_CAPABILITY_REGISTRY,
    ModelCapabilityRegistry,
    ResolvedCapability,
    normalize_model_name,
    strip_thinking_keys,
)
from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.handoff import (
    DEFAULT_HANDOFF_POLICY,
    HandoffPolicy,
    prepare_handoff_messages,
    to_anthropic_messages,
    to_google_genai_contents,
    to_openai_completions_messages,
    to_openai_responses_input,
)
from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY, ProviderPreset, ProviderPresetRegistry
from tidaltolabs.agent_llm.types import (
    ChatOptions,
    LlmContentBlock,
    LlmMessage,
    ModelSpec,
    ProviderConfig,
    UnsupportedParamPolicy,
    coerce_llm_message,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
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


@dataclass(frozen=True)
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
        and (
            ctx.options.enable_thinking is True
            or "thinking" in body
            or bool(ctx.options.reasoning_effort)
        )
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


def _record_diagnostic(policy: UnsupportedParamPolicy, diagnostics: list[str], code: str, detail: str) -> None:
    if policy == "raise":
        raise LlmError("UNSUPPORTED_PARAM", detail, status_code=400, retryable=False)
    diagnostics.append(code)
    if policy == "warn":
        logger.warning("[agent-llm] %s (%s)", detail, code)
    else:
        logger.debug("[agent-llm] %s (%s)", detail, code)


def _strip_cache_control_from_messages(msgs: list[dict[str, Any]]) -> None:
    for msg in msgs:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    part.pop("cache_control", None)


def prepare_messages_for_target(
    messages: Sequence[LlmMessage | Any],
    *,
    target_model: str,
    target_api: str,
    resolved_cap: ResolvedCapability,
    diagnostics: list[str] | None = None,
    handoff_policy: HandoffPolicy | None = None,
) -> list[LlmMessage]:
    """针对目标模型与协议执行切模清洗与同模型签名/同轮思考保真（类 DSH replay.ts）。"""
    diag = diagnostics if diagnostics is not None else []
    coerced = [coerce_llm_message(m) for m in messages]
    last_user_idx = -1
    for i, m in enumerate(coerced):
        if m.role == "user":
            last_user_idx = i

    norm_target = normalize_model_name(target_model)
    require_loop_thinking = bool(resolved_cap.compat.get("requires_reasoning_content_in_tool_loop"))
    cleaned: list[LlmMessage] = []

    for idx, msg in enumerate(coerced):
        if msg.role != "assistant":
            cleaned.append(msg)
            continue

        src_model = msg.metadata.get("source_model")
        src_api = msg.metadata.get("source_api")
        same_model = src_model is None or normalize_model_name(str(src_model)) == norm_target
        same_api = src_api is None or str(src_api) == target_api
        is_compatible_replay = same_model and same_api
        # 对带加密签名的消息要求存在明确来源元数据（或显式 preserve_thinking），防止未知来源签名跨网关触发 400
        has_verified_source = (src_model is not None and src_api is not None) or bool(
            msg.metadata.get("preserve_thinking")
        )

        # 跨轮次旧 assistant 的思考块在默认策略下剥离，仅保留最近 user 之后工具循环或显式 preserve_thinking
        in_active_tool_loop = idx > last_user_idx and bool(
            msg.metadata.get("preserve_thinking") or require_loop_thinking
        )

        new_blocks: list[LlmContentBlock] = []
        new_meta = dict(msg.metadata)

        for blk in msg.blocks:
            if blk.type == "thinking":
                if not is_compatible_replay:
                    if blk.signature:
                        diag.append("stripped_foreign_thinking_signature")
                    else:
                        diag.append("stripped_foreign_thinking")
                    continue
                if blk.signature and not has_verified_source:
                    diag.append("stripped_unverified_thinking_signature")
                    continue
                if target_api == "anthropic-messages":
                    if not blk.signature:
                        diag.append("stripped_unsigned_anthropic_thinking")
                        continue
                    new_blocks.append(blk)
                    continue
                if target_api == "google-genai":
                    if blk.signature:
                        new_blocks.append(blk)
                    continue
                if target_api == "openai-completions":
                    if in_active_tool_loop or msg.metadata.get("preserve_thinking"):
                        new_blocks.append(blk)
                    continue
                continue

            if blk.type == "redacted_thinking":
                if is_compatible_replay and has_verified_source and target_api == "anthropic-messages" and blk.data:
                    new_blocks.append(blk)
                else:
                    diag.append("stripped_redacted_thinking")
                continue

            if blk.type == "tool_call":
                if blk.signature and (
                    not is_compatible_replay or not has_verified_source or target_api != "google-genai"
                ):
                    diag.append("stripped_foreign_thought_signature")
                    blk = LlmContentBlock(
                        type="tool_call",
                        call_id=blk.call_id,
                        name=blk.name,
                        arguments=dict(blk.arguments),
                    )
                new_blocks.append(blk)
                continue

            new_blocks.append(blk)

        if not is_compatible_replay or not has_verified_source or target_api != "google-genai":
            if "thought_signatures" in new_meta:
                new_meta.pop("thought_signatures", None)
                if "stripped_foreign_thought_signature" not in diag:
                    diag.append("stripped_foreign_thought_signature")

        if not new_blocks:
            new_blocks.append(LlmContentBlock(type="text", text=""))
        cleaned.append(LlmMessage(role=msg.role, blocks=tuple(new_blocks), metadata=new_meta))

    # 继续走标准模态降级与 tool call id 归一化（thinking 已由上方精确判定处理，传 preserve 保持）
    return prepare_handoff_messages(
        cleaned,
        target_model=target_model,
        target_api=target_api,
        supported_modalities=resolved_cap.input_modalities,
        unsupported_modality_policy="degrade_to_text",
        thinking_policy="preserve",
        normalize_tool_call_ids=True,
        handoff_policy=handoff_policy,
    )


def _clamp_temperature(
    raw_temp: float | None,
    resolved: ResolvedCapability,
    policy: UnsupportedParamPolicy,
    diagnostics: list[str],
) -> float | None:
    if raw_temp is None:
        return None
    val = float(raw_temp)
    min_t = resolved.compat.get("min_temperature")
    max_t = resolved.compat.get("max_temperature")
    if isinstance(min_t, (int, float)) and val < float(min_t):
        _record_diagnostic(
            policy,
            diagnostics,
            f"clamped_min_temperature:{val}->{min_t}",
            f"模型最小温度下界为 {min_t}，已拒绝或钳制 temperature={val}",
        )
        return float(min_t)
    if isinstance(max_t, (int, float)) and val > float(max_t):
        _record_diagnostic(
            policy,
            diagnostics,
            f"clamped_max_temperature:{val}->{max_t}",
            f"模型最大温度上界为 {max_t}，已拒绝或钳制 temperature={val}",
        )
        return float(max_t)
    return val


def _unwrap_reasoning_effort(val: Any) -> str | None:
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _effective_max_tokens(ctx: TransformContext) -> int:
    """按 chat options > resolved 能力表上限 > model 声明 > 保守默认值 16384 顺序计算最终输出 token 上限。"""
    return int(ctx.options.max_tokens or ctx.resolved.max_output_tokens or ctx.model.max_output_tokens or 16_384)


def _assemble_openai_completions(
    ctx: TransformContext,
    prepared_msgs: list[LlmMessage],
    tools: Sequence[dict[str, Any]],
    diagnostics: list[str],
) -> dict[str, Any]:
    opts = ctx.options
    compat = ctx.resolved.compat
    wire_msgs = to_openai_completions_messages(
        prepared_msgs,
        use_developer_role=bool(compat.get("supports_developer_role", False)),
        flatten_text_content_list=bool(compat.get("flatten_text_content_list", False)),
        non_null_assistant_content=bool(compat.get("requires_non_null_assistant_content", False)),
        include_reasoning_content=bool(compat.get("requires_reasoning_content_in_tool_loop", False)),
        include_tool_result_name=bool(compat.get("requires_tool_result_name", False)),
        handoff_policy=ctx.handoff_policy,
    )
    if bool(compat.get("drop_cache_control", True)):
        _strip_cache_control_from_messages(wire_msgs)

    body: dict[str, Any] = {
        "model": ctx.model.model_name,
        "messages": wire_msgs,
        "stream": ctx.stream,
    }
    if ctx.stream and bool(compat.get("supports_usage_in_streaming", True)):
        body["stream_options"] = {"include_usage": True}

    max_tokens = _effective_max_tokens(ctx)
    max_field = str(compat.get("max_tokens_field") or "max_tokens")
    body[max_field] = max_tokens

    # 判断思维开关与工作流格式
    eff_ctrl = str(compat.get("thinking_control") or ctx.resolved.thinking_toggle or "none")

    reasoning_active = False
    thinking_managed = False

    if eff_ctrl == "qwen_chat_template" and opts.enable_thinking is not None:
        eff_thinking = bool(opts.enable_thinking)
        template_kwargs: dict[str, Any] = {"enable_thinking": eff_thinking}
        if eff_thinking:
            reasoning_active = True
            if opts.preserve_thinking is not None:
                template_kwargs["preserve_thinking"] = opts.preserve_thinking
            if opts.reasoning_effort:
                eff_str = _unwrap_reasoning_effort(opts.reasoning_effort)
                if eff_str:
                    body["reasoning_effort"] = eff_str
        body["chat_template_kwargs"] = template_kwargs
        thinking_managed = True
    elif eff_ctrl == "dashscope" and (opts.enable_thinking is not None or opts.thinking_budget_tokens is not None):
        eff_thinking = True if opts.enable_thinking is None else bool(opts.enable_thinking)
        body["enable_thinking"] = eff_thinking
        if eff_thinking:
            reasoning_active = True
            if opts.thinking_budget_tokens is not None:
                body["thinking_budget"] = int(opts.thinking_budget_tokens)
        thinking_managed = True
    elif eff_ctrl in ("deepseek_thinking", "zai") and (
        opts.enable_thinking is not None or opts.clear_thinking is not None
    ):
        t_obj: dict[str, Any] = {}
        if opts.enable_thinking is not None:
            t_obj["type"] = "enabled" if opts.enable_thinking else "disabled"
            reasoning_active = bool(opts.enable_thinking)
        else:
            t_obj["type"] = "enabled"
            reasoning_active = True
        if opts.clear_thinking is not None and eff_ctrl == "zai":
            t_obj["clear_thinking"] = bool(opts.clear_thinking)
        body["thinking"] = t_obj
        if opts.reasoning_effort and reasoning_active:
            eff_str = _unwrap_reasoning_effort(opts.reasoning_effort)
            if eff_str:
                body["reasoning_effort"] = eff_str
        thinking_managed = True
    elif eff_ctrl == "volcengine" and opts.enable_thinking is not None:
        body["thinking"] = {"type": "enabled" if opts.enable_thinking else "disabled"}
        reasoning_active = bool(opts.enable_thinking)
        thinking_managed = True
    elif eff_ctrl == "minimax" and opts.enable_thinking is not None:
        body["reasoning_split"] = bool(opts.enable_thinking)
        reasoning_active = bool(opts.enable_thinking)
        thinking_managed = True
    elif eff_ctrl == "ollama" and opts.enable_thinking is not None:
        body["think"] = bool(opts.enable_thinking)
        reasoning_active = bool(opts.enable_thinking)
        thinking_managed = True
    elif eff_ctrl == "openrouter":
        eff_str = _unwrap_reasoning_effort(opts.reasoning_effort)
        if eff_str:
            body["reasoning"] = {"effort": eff_str}
            reasoning_active = eff_str.lower() != "none"
            thinking_managed = True
        elif opts.enable_thinking is not None:
            body["reasoning"] = {"enabled": bool(opts.enable_thinking)}
            reasoning_active = bool(opts.enable_thinking)
            thinking_managed = True
    elif eff_ctrl == "openai_effort" and opts.reasoning_effort:
        eff_str = _unwrap_reasoning_effort(opts.reasoning_effort)
        if eff_str:
            body["reasoning_effort"] = eff_str
            reasoning_active = eff_str.lower() != "none"
            thinking_managed = True

    if eff_ctrl == "zai" and compat.get("zai_tool_stream") and ctx.stream and tools:
        body["tool_stream"] = True

    # vLLM / SGLang / llama.cpp 等 top-level 推理预算字段投影（显式关闭思考时不注入冲突预算）
    budget_field = str(compat.get("thinking_budget_field") or "none")
    if (
        opts.enable_thinking is not False
        and opts.thinking_budget_tokens is not None
        and budget_field != "none"
        and budget_field not in body
    ):
        body[budget_field] = int(opts.thinking_budget_tokens)

    # 采样参数 + 分级裁剪/钳制
    temp = _clamp_temperature(opts.temperature, ctx.resolved, ctx.policy, diagnostics)
    if temp is not None:
        if reasoning_active and not bool(compat.get("supports_temperature_with_thinking", True)):
            _record_diagnostic(
                ctx.policy,
                diagnostics,
                "dropped_temperature_with_thinking",
                f"模型 {ctx.model.model_name} 启用推理时不支持 temperature={temp}",
            )
        else:
            body["temperature"] = temp

    if opts.top_p is not None:
        if reasoning_active and not bool(compat.get("supports_temperature_with_thinking", True)):
            _record_diagnostic(
                ctx.policy,
                diagnostics,
                "dropped_top_p_with_thinking",
                f"模型 {ctx.model.model_name} 启用推理时不支持 top_p={opts.top_p}",
            )
        else:
            body["top_p"] = opts.top_p

    if opts.presence_penalty is not None:
        if not bool(compat.get("supports_presence_penalty", True)) or (
            reasoning_active and not bool(compat.get("supports_temperature_with_thinking", True))
        ):
            _record_diagnostic(
                ctx.policy,
                diagnostics,
                "dropped_presence_penalty",
                f"模型 {ctx.model.model_name} 当前模式不支持 presence_penalty={opts.presence_penalty}",
            )
        else:
            body["presence_penalty"] = opts.presence_penalty

    if opts.top_k is not None:
        if compat.get("supports_top_k") is False:
            _record_diagnostic(
                ctx.policy,
                diagnostics,
                "dropped_top_k",
                f"网关/模型 {ctx.model.model_name} 不支持 top_k={opts.top_k}",
            )
        else:
            body["top_k"] = opts.top_k

    if opts.stop:
        body["stop"] = list(opts.stop)

    if opts.response_format is not None:
        body["response_format"] = copy.deepcopy(opts.response_format)

    if tools:
        tool_list = [copy.deepcopy(t) for t in tools]
        if bool(compat.get("drop_cache_control", True)):
            for t in tool_list:
                if isinstance(t, dict):
                    t.pop("cache_control", None)
        body["tools"] = tool_list
        if opts.tool_choice is not None:
            body["tool_choice"] = copy.deepcopy(opts.tool_choice)

    if opts.extra_params:
        extra = dict(opts.extra_params)
        if thinking_managed and bool(compat.get("strip_conflicting_thinking_keys", True)):
            extra = strip_thinking_keys(extra, source=f"model:{ctx.model.id}")
        body.update(extra)

    return body


def _assemble_openai_responses(
    ctx: TransformContext,
    prepared_msgs: list[LlmMessage],
    tools: Sequence[dict[str, Any]],
    diagnostics: list[str],
) -> dict[str, Any]:
    opts = ctx.options
    instructions, input_items = to_openai_responses_input(prepared_msgs, handoff_policy=ctx.handoff_policy)
    body: dict[str, Any] = {
        "model": ctx.model.model_name,
        "input": input_items,
        "max_output_tokens": _effective_max_tokens(ctx),
        "stream": ctx.stream,
    }
    if instructions:
        body["instructions"] = instructions

    reasoning_active = False
    thinking_managed = False
    eff_effort = _unwrap_reasoning_effort(opts.reasoning_effort)
    if eff_effort:
        reasoning_obj: dict[str, Any] = {"effort": eff_effort}
        if eff_effort.lower() != "none":
            reasoning_obj["summary"] = "auto"
            reasoning_active = True
        body["reasoning"] = reasoning_obj
        thinking_managed = True
    elif opts.enable_thinking is True:
        body["reasoning"] = {"effort": "medium", "summary": "auto"}
        reasoning_active = True
        thinking_managed = True
    elif opts.enable_thinking is False:
        thinking_managed = True

    temp = _clamp_temperature(opts.temperature, ctx.resolved, ctx.policy, diagnostics)
    if temp is not None:
        if reasoning_active and not bool(ctx.resolved.compat.get("supports_temperature_with_thinking", True)):
            _record_diagnostic(
                ctx.policy,
                diagnostics,
                "dropped_temperature_with_thinking",
                f"Responses 推理模型 {ctx.model.model_name} 开启思考时不支持 temperature={temp}",
            )
        else:
            body["temperature"] = temp

    if opts.top_p is not None:
        if reasoning_active and not bool(ctx.resolved.compat.get("supports_temperature_with_thinking", True)):
            _record_diagnostic(
                ctx.policy,
                diagnostics,
                "dropped_top_p_with_thinking",
                f"Responses 推理模型 {ctx.model.model_name} 开启思考时不支持 top_p={opts.top_p}",
            )
        else:
            body["top_p"] = opts.top_p

    if opts.top_k is not None:
        _record_diagnostic(
            ctx.policy,
            diagnostics,
            "dropped_top_k",
            "OpenAI Responses API 不支持 top_k",
        )
    if opts.stop:
        _record_diagnostic(
            ctx.policy,
            diagnostics,
            "dropped_stop",
            "OpenAI Responses API 不支持 stop 参数",
        )

    if opts.response_format is not None:
        rf = dict(opts.response_format)
        if rf.get("type") == "json_schema" and isinstance(rf.get("json_schema"), Mapping):
            js = dict(rf["json_schema"])
            text_fmt: dict[str, Any] = {
                "type": "json_schema",
                "name": str(js.get("name") or "response_schema"),
                "schema": js.get("schema") or {"type": "object"},
            }
            if "strict" in js:
                text_fmt["strict"] = bool(js["strict"])
            body["text"] = {"format": text_fmt}
        else:
            body["text"] = {"format": rf}

    if tools:
        mapped_tools: list[dict[str, Any]] = []
        for t in tools:
            raw_fn = t.get("function")
            fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else t
            mapped_tools.append({
                "type": "function",
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
            })
        body["tools"] = mapped_tools
        if opts.tool_choice is not None:
            if isinstance(opts.tool_choice, Mapping) and isinstance(opts.tool_choice.get("function"), Mapping):
                body["tool_choice"] = {"type": "function", "name": opts.tool_choice["function"].get("name")}
            else:
                body["tool_choice"] = opts.tool_choice

    if opts.extra_params:
        extra = dict(opts.extra_params)
        if thinking_managed and bool(ctx.resolved.compat.get("strip_conflicting_thinking_keys", True)):
            extra = strip_thinking_keys(extra, source=f"model:{ctx.model.id}")
        else:
            extra_reasoning = extra.pop("reasoning", None)
            if isinstance(extra_reasoning, Mapping) and isinstance(body.get("reasoning"), dict):
                body["reasoning"] = {**body["reasoning"], **dict(extra_reasoning)}
            elif extra_reasoning is not None:
                body["reasoning"] = extra_reasoning
        extra_text = extra.pop("text", None)
        if isinstance(extra_text, Mapping) and isinstance(body.get("text"), dict):
            body["text"] = {**body["text"], **dict(extra_text)}
        elif extra_text is not None:
            body["text"] = extra_text
        body.update(extra)
    return body


def _assemble_anthropic_messages(
    ctx: TransformContext,
    prepared_msgs: list[LlmMessage],
    tools: Sequence[dict[str, Any]],
    diagnostics: list[str],
) -> dict[str, Any]:
    opts = ctx.options
    use_cache = str(ctx.resolved.compat.get("cache_strategy") or "") == "anthropic_cache_control"
    system_payload, msgs = to_anthropic_messages(
        prepared_msgs,
        enable_cache_control=use_cache,
        handoff_policy=ctx.handoff_policy,
    )
    max_toks = _effective_max_tokens(ctx)
    body: dict[str, Any] = {
        "model": ctx.model.model_name,
        "messages": msgs,
        "max_tokens": max_toks,
        "stream": ctx.stream,
    }
    if system_payload is not None:
        body["system"] = system_payload

    thinking_on = opts.enable_thinking is True or (
        opts.enable_thinking is None and opts.thinking_budget_tokens is not None
    )
    if thinking_on:
        raw_budget = 4096 if opts.thinking_budget_tokens is None else int(opts.thinking_budget_tokens)
        budget = raw_budget
        max_out_cap = ctx.resolved.max_output_tokens or ctx.model.max_output_tokens
        if max_out_cap is not None and 0 < max_out_cap <= 1024:
            # Anthropic 要求 budget_tokens >= 1024 且 max_tokens > budget_tokens；上限 <= 1024 时不可满足
            _record_diagnostic(
                ctx.policy,
                diagnostics,
                f"anthropic_thinking_budget_unsatisfiable:{max_out_cap}",
                f"Anthropic 输出上限 {max_out_cap} <= 1024，无法满足最小扩展思考预算要求，已跳过启用 thinking",
            )
            thinking_on = False
        else:
            if budget < 1024:
                budget = 1024
                _record_diagnostic(
                    ctx.policy,
                    diagnostics,
                    f"clamped_min_anthropic_thinking_budget:{raw_budget}->1024",
                    f"Anthropic 扩展思考预算最小为 1024，已将 thinking_budget_tokens={raw_budget} 钳制为 1024",
                )
            if max_toks <= budget:
                desired_max = budget + 1024
                if max_out_cap is not None and max_out_cap > 0 and desired_max > max_out_cap:
                    body["max_tokens"] = max_out_cap
                    _record_diagnostic(
                        ctx.policy,
                        diagnostics,
                        f"clamped_anthropic_max_tokens:{desired_max}->{max_out_cap}",
                        f"Anthropic max_tokens={desired_max} 超出模型输出上限 {max_out_cap}，已钳制",
                    )
                    if budget >= max_out_cap:
                        orig_budget = budget
                        budget = max(1024, max_out_cap - 1024)
                        _record_diagnostic(
                            ctx.policy,
                            diagnostics,
                            f"clamped_anthropic_thinking_budget:{orig_budget}->{budget}",
                            f"Anthropic thinking_budget_tokens={orig_budget} 超出可用输出上限，已钳制为 {budget}",
                        )
                else:
                    body["max_tokens"] = desired_max
                    diagnostics.append(f"raised_anthropic_max_tokens:{max_toks}->{desired_max}")
            body["thinking"] = {"type": "enabled", "budget_tokens": budget}
    if thinking_on:
        if opts.temperature is not None and abs(float(opts.temperature) - 1.0) < 1e-6:
            body["temperature"] = opts.temperature
        elif opts.temperature is not None:
            _record_diagnostic(
                ctx.policy,
                diagnostics,
                "dropped_anthropic_temperature_with_thinking",
                f"Anthropic 启用扩展思考时要求 temperature=1.0 或省略，已处理 temperature={opts.temperature}",
            )
        if opts.top_p is not None:
            _record_diagnostic(
                ctx.policy,
                diagnostics,
                "dropped_anthropic_top_p_with_thinking",
                "Anthropic 启用扩展思考时不支持 top_p",
            )
    else:
        temp = _clamp_temperature(opts.temperature, ctx.resolved, ctx.policy, diagnostics)
        if temp is not None:
            body["temperature"] = temp
        if opts.top_p is not None:
            if temp is not None and bool(ctx.resolved.compat.get("mutually_exclusive_temp_top_p", True)):
                _record_diagnostic(
                    ctx.policy,
                    diagnostics,
                    "dropped_top_p_mutually_exclusive_with_temperature",
                    "Anthropic 禁止同时传 temperature 与 top_p，优先保留 temperature 并忽略 top_p",
                )
            else:
                body["top_p"] = opts.top_p

    if opts.top_k is not None:
        if thinking_on:
            _record_diagnostic(
                ctx.policy,
                diagnostics,
                "dropped_anthropic_top_k_with_thinking",
                "Anthropic 启用扩展思考时不支持 top_k",
            )
        else:
            body["top_k"] = opts.top_k
    if opts.stop:
        body["stop_sequences"] = list(opts.stop)

    if opts.response_format is not None:
        rf = opts.response_format
        rf_type = rf.get("type")
        if rf_type == "json_schema" and isinstance(rf.get("json_schema"), Mapping):
            schema = rf["json_schema"].get("schema") or {"type": "object"}
            body["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        elif rf_type == "json_object":
            body["output_config"] = {"format": {"type": "json_schema", "schema": {"type": "object"}}}
        elif rf_type not in (None, "text"):
            _record_diagnostic(
                ctx.policy,
                diagnostics,
                "dropped_unsupported_response_format",
                f"Anthropic 不支持 response_format.type={rf_type!r}",
            )

    if tools:
        mapped: list[dict[str, Any]] = []
        for t in tools:
            raw_fn = t.get("function")
            fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else t
            mapped.append({
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            })
        if use_cache and mapped:
            mapped[-1]["cache_control"] = {"type": "ephemeral"}
        body["tools"] = mapped
        if opts.tool_choice is not None:
            if opts.tool_choice == "auto":
                body["tool_choice"] = {"type": "auto"}
            elif opts.tool_choice == "required":
                if thinking_on:
                    _record_diagnostic(
                        ctx.policy,
                        diagnostics,
                        "downgraded_anthropic_tool_choice_with_thinking",
                        "Anthropic 启用扩展思考时不支持 forced tool_choice='required'，已降级为 auto",
                    )
                    body["tool_choice"] = {"type": "auto"}
                else:
                    body["tool_choice"] = {"type": "any"}
            elif opts.tool_choice == "none":
                body["tool_choice"] = {"type": "none"}
            elif isinstance(opts.tool_choice, Mapping):
                fn_meta = opts.tool_choice.get("function")
                if isinstance(fn_meta, Mapping) and fn_meta.get("name"):
                    if thinking_on:
                        _record_diagnostic(
                            ctx.policy,
                            diagnostics,
                            "downgraded_anthropic_tool_choice_with_thinking",
                            f"Anthropic 启用扩展思考时不支持指定工具 {fn_meta['name']!r}，已降级为 auto",
                        )
                        body["tool_choice"] = {"type": "auto"}
                    else:
                        body["tool_choice"] = {"type": "tool", "name": str(fn_meta["name"])}
                else:
                    body["tool_choice"] = dict(opts.tool_choice)

    if opts.extra_params:
        extra = dict(opts.extra_params)
        if (thinking_on or opts.enable_thinking is not None) and bool(
            ctx.resolved.compat.get("strip_conflicting_thinking_keys", True)
        ):
            extra = strip_thinking_keys(extra, source=f"model:{ctx.model.id}")
        body.update(extra)
    return body


def _assemble_google_genai(
    ctx: TransformContext,
    prepared_msgs: list[LlmMessage],
    tools: Sequence[dict[str, Any]],
    diagnostics: list[str],
) -> dict[str, Any]:
    opts = ctx.options
    sys_inst, contents = to_google_genai_contents(
        prepared_msgs,
        include_thought_parts=True,
        handoff_policy=ctx.handoff_policy,
    )
    gen_cfg: dict[str, Any] = {"maxOutputTokens": _effective_max_tokens(ctx)}

    temp = _clamp_temperature(opts.temperature, ctx.resolved, ctx.policy, diagnostics)
    if temp is not None:
        gen_cfg["temperature"] = temp
    if opts.top_p is not None:
        gen_cfg["topP"] = opts.top_p
    if opts.top_k is not None:
        gen_cfg["topK"] = int(opts.top_k)
    if opts.stop:
        gen_cfg["stopSequences"] = list(opts.stop)

    if opts.response_format is not None:
        rf = opts.response_format
        if rf.get("type") in ("json_object", "json_schema"):
            gen_cfg["responseMimeType"] = "application/json"
            if rf.get("type") == "json_schema" and isinstance(rf.get("json_schema"), Mapping):
                schema = rf["json_schema"].get("schema")
                if isinstance(schema, Mapping):
                    gen_cfg["responseSchema"] = dict(schema)

    thinking_managed = bool(
        opts.enable_thinking is not None
        or opts.thinking_budget_tokens is not None
        or (bool(ctx.resolved.compat.get("uses_thinking_level")) and opts.reasoning_effort)
    )
    if thinking_managed:
        thinking_cfg: dict[str, Any] = {}
        if opts.enable_thinking is False:
            thinking_cfg["includeThoughts"] = False
            thinking_cfg["thinkingBudget"] = 0
        else:
            thinking_cfg["includeThoughts"] = True
            if bool(ctx.resolved.compat.get("uses_thinking_level")) and opts.reasoning_effort:
                effort_str = _unwrap_reasoning_effort(opts.reasoning_effort)
                if effort_str:
                    thinking_cfg["thinkingLevel"] = effort_str.upper()
            elif opts.thinking_budget_tokens is not None:
                thinking_cfg["thinkingBudget"] = int(opts.thinking_budget_tokens)
        gen_cfg["thinkingConfig"] = thinking_cfg

    body: dict[str, Any] = {
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    if sys_inst is not None:
        body["systemInstruction"] = sys_inst

    if tools:
        decls = []
        for t in tools:
            raw_fn = t.get("function")
            fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else t
            decls.append({
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            })
        body["tools"] = [{"functionDeclarations": decls}]
        if opts.tool_choice is not None:
            if opts.tool_choice == "auto":
                body["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
            elif opts.tool_choice == "required":
                body["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
            elif opts.tool_choice == "none":
                body["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
            elif isinstance(opts.tool_choice, Mapping):
                fn_meta = opts.tool_choice.get("function")
                if isinstance(fn_meta, Mapping) and fn_meta.get("name"):
                    body["toolConfig"] = {
                        "functionCallingConfig": {
                            "mode": "ANY",
                            "allowedFunctionNames": [str(fn_meta["name"])],
                        }
                    }

    if opts.extra_params:
        extra = dict(opts.extra_params)
        if thinking_managed and bool(ctx.resolved.compat.get("strip_conflicting_thinking_keys", True)):
            extra = strip_thinking_keys(extra, source=f"model:{ctx.model.id}")
        extra_gen_cfg = extra.pop("generationConfig", None)
        if isinstance(extra_gen_cfg, Mapping) and isinstance(body.get("generationConfig"), dict):
            body["generationConfig"] = {**body["generationConfig"], **dict(extra_gen_cfg)}
        elif extra_gen_cfg is not None:
            body["generationConfig"] = extra_gen_cfg
        body.update(extra)
    return body


def _default_endpoint(api: str, provider: ProviderConfig, model: ModelSpec, *, stream: bool) -> str:
    base = provider.base_url.rstrip("/")
    explicit_path = model.compat.get("endpoint_path")
    if explicit_path:
        path = str(explicit_path)
        if not path.startswith("/"):
            path = f"/{path}"
        return f"{base}{path}"

    if api == "openai-completions":
        return f"{base}/chat/completions"
    if api == "openai-responses":
        return f"{base}/responses"
    if api == "anthropic-messages":
        # 兼容将 base_url 配到 .../v1 的中转网关与官方根地址，避免拼出 /v1/v1/messages
        msg_path = "/messages" if base.endswith("/v1") else "/v1/messages"
        return f"{base}{msg_path}"
    if api == "google-genai":
        action = "streamGenerateContent" if stream else "generateContent"
        return f"{base}/models/{model.model_name}:{action}"
    return base


def assemble_chat_request(
    *,
    provider: ProviderConfig,
    model: ModelSpec,
    messages: Sequence[LlmMessage | Any],
    tools: Sequence[dict[str, Any]] = (),
    options: ChatOptions | None = None,
    stream: bool = True,
    capability_registry: ModelCapabilityRegistry | None = None,
    preset_registry: ProviderPresetRegistry | None = None,
    transform_registry: RequestTransformRegistry | None = None,
    handoff_policy: HandoffPolicy | None = None,
) -> AssembledRequest:
    """五步统一装配管线（既用于真实 Wire 发送，也支持消费方零网络开销干跑自证）。"""
    cap_reg = capability_registry or DEFAULT_CAPABILITY_REGISTRY
    pre_reg = preset_registry or DEFAULT_PRESET_REGISTRY
    tr_reg = transform_registry or DEFAULT_TRANSFORM_REGISTRY
    eff_handoff = handoff_policy or DEFAULT_HANDOFF_POLICY
    opts = options or ChatOptions()

    # 1. 网关预设与四层能力叠加解析
    preset = pre_reg.detect(provider)
    resolved = cap_reg.resolve(
        model.model_name,
        provider_preset=preset.id,
        preset_compat=preset.default_compat,
        model_compat=model.compat,
        api=model.api,
        context_window_override=model.context_window,
        max_output_tokens_override=model.max_output_tokens,
    )
    raw_policy = opts.unsupported_param_policy or resolved.compat.get("unsupported_param_policy")
    policy: UnsupportedParamPolicy = (
        raw_policy if raw_policy in ("warn", "drop", "raise") else "warn"
    )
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

    # 2. 消息预处理 + 跨模型签名保护
    prepared_msgs = prepare_messages_for_target(
        messages,
        target_model=model.model_name,
        target_api=model.api,
        resolved_cap=resolved,
        diagnostics=diagnostics,
        handoff_policy=eff_handoff,
    )

    # 3. 构造标准 Wire 协议请求体并执行参数治理
    if model.api == "openai-completions":
        body = _assemble_openai_completions(ctx, prepared_msgs, tools, diagnostics)
    elif model.api == "openai-responses":
        body = _assemble_openai_responses(ctx, prepared_msgs, tools, diagnostics)
    elif model.api == "anthropic-messages":
        body = _assemble_anthropic_messages(ctx, prepared_msgs, tools, diagnostics)
    elif model.api == "google-genai":
        body = _assemble_google_genai(ctx, prepared_msgs, tools, diagnostics)
    else:
        raise LlmError(
            "UNSUPPORTED_WIRE_API",
            f"不支持的 Chat Wire API: {model.api!r}",
            status_code=400,
            retryable=False,
        )

    # 4. 构造请求 URL、Headers 与 Query Params
    url = _default_endpoint(model.api, provider, model, stream=stream)
    extra_headers: dict[str, str] = {}
    if model.api == "anthropic-messages" and not any(
        k.lower() == "anthropic-version" for k in provider.default_headers
    ):
        extra_headers["anthropic-version"] = "2023-06-01"
    headers = build_request_headers(provider, extra=extra_headers)
    params = provider.auth.build_query_params()
    if model.api == "google-genai" and stream:
        params["alt"] = "sse"

    # 5. 执行声明的纯函数微钩子
    for t_name in resolved.transform_names:
        fn = tr_reg.get(t_name)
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
