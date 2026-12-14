"""agent-llm 三层配置模型与四类统一运行时数据结构。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

ModelKind = Literal["chat", "decision", "embedding", "rerank"]
AuthType = Literal["none", "bearer", "header", "query"]
MessageRole = Literal["system", "user", "assistant", "tool"]
UnsupportedParamPolicy = Literal["warn", "drop", "raise"]
NormalizedFinishReason = Literal["stop", "tool_calls", "length", "content_filter", "unknown"]


def normalize_finish_reason(
    raw: str | None,
    *,
    has_tool_calls: bool = False,
) -> NormalizedFinishReason:
    """将各主流协议的结束原因归一化为统一枚举（不影响原 finish_reason 透传）。"""
    text = (raw or "").strip().lower()
    if text in {"tool_calls", "tool_use", "function_call"}:
        return "tool_calls"
    if text in {"length", "max_tokens", "max_output_tokens"}:
        return "length"
    if text in {"content_filter", "safety", "recitation", "refusal", "blocklist", "prohibited_content", "spii"}:
        return "content_filter"
    if has_tool_calls and text in {"", "stop", "end_turn"}:
        return "tool_calls"
    if text in {"stop", "end_turn", "stop_sequence", "completed"}:
        return "stop"
    if not text:
        return "stop"
    return "unknown"


@dataclass(frozen=True)
class AuthConfig:
    """供应商认证配置，支持环境变量占位符与安全脱敏。"""

    type: AuthType = "bearer"
    token: str = ""
    header_name: str = "Authorization"
    query_param: str = "key"

    def build_headers(self) -> dict[str, str]:
        """构造用于 HTTP 请求的认证头（不包含空凭据）。"""
        if self.type == "none" or not self.token:
            return {}
        if self.type == "bearer":
            return {"Authorization": f"Bearer {self.token}"}
        if self.type == "header":
            return {self.header_name: self.token}
        return {}

    def build_query_params(self) -> dict[str, str]:
        """构造用于 URL 查询参数的认证字段。"""
        if self.type == "query" and self.token:
            return {self.query_param: self.token}
        return {}

    def __repr__(self) -> str:
        masked = "***" if self.token else ""
        return f"AuthConfig(type={self.type!r}, token={masked!r}, header_name={self.header_name!r})"


@dataclass(frozen=True)
class ProviderConfig:
    """Layer 2：供应商端点与连接参数配置。"""

    id: str
    base_url: str
    auth: AuthConfig = field(default_factory=AuthConfig)
    timeout_ms: int = 60_000
    max_retries: int = 1
    default_headers: dict[str, str] = field(default_factory=dict)
    proxy_url: str | None = None
    preset: str | None = None
    extra_options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_preset(
        cls,
        preset_id: str,
        *,
        api_key: str = "",
        id: str | None = None,
        base_url: str | None = None,
        timeout_ms: int = 60_000,
        max_retries: int = 1,
        default_headers: Mapping[str, str] | None = None,
        proxy_url: str | None = None,
        api_version: str | None = None,
    ) -> ProviderConfig:
        """从内置或扩展网关预设快速构造标准 ProviderConfig。"""
        from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY

        preset = DEFAULT_PRESET_REGISTRY.get(preset_id)
        if preset is None:
            from tidaltolabs.agent_llm.errors import ProviderConfigError

            raise ProviderConfigError(f"未找到名为 {preset_id!r} 的网关预设")
        return preset.build_provider(
            api_key=api_key,
            id=id,
            base_url=base_url,
            timeout_ms=timeout_ms,
            max_retries=max_retries,
            default_headers=default_headers,
            proxy_url=proxy_url,
            api_version=api_version,
        )


@dataclass(frozen=True)
class ChatCompat:
    """对话模型协议兼容声明，消除不同供应商微差异。"""

    reasoning_extract: Literal["auto", "reasoning_content", "reasoning", "both", "think_tag", "none"] = "auto"
    thinking_control: Literal[
        "auto",
        "none",
        "deepseek_thinking",
        "qwen_vllm",
        "qwen_chat_template",
        "dashscope",
        "zai",
        "volcengine",
        "minimax",
        "openrouter",
        "ollama",
        "openai_effort",
        "anthropic_budget",
        "gemini_budget",
    ] = "auto"
    thinking_budget_field: Literal[
        "none",
        "thinking_token_budget",
        "thinking_budget",
        "thinking_budget_tokens",
    ] = "none"
    cache_strategy: Literal["none", "prefix_append_only", "anthropic_cache_control"] = "prefix_append_only"
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    supports_strict_tools: bool = True
    supports_developer_role: bool = False
    supports_usage_in_streaming: bool = True
    supports_top_k: bool | None = None
    supports_presence_penalty: bool = True
    supports_temperature_with_thinking: bool = True
    mutually_exclusive_temp_top_p: bool = False
    min_temperature: float | None = None
    max_temperature: float | None = None
    flatten_text_content_list: bool = False
    requires_non_null_assistant_content: bool = False
    requires_reasoning_content_in_tool_loop: bool = False
    requires_tool_result_name: bool = False
    zai_tool_stream: bool = False
    drop_cache_control: bool = True
    endpoint_path: str | None = None
    reasoning_fallback_into_content: bool | None = None
    strip_conflicting_thinking_keys: bool = True
    unsupported_param_policy: UnsupportedParamPolicy = "warn"


@dataclass(frozen=True)
class DecisionCompat:
    """结构化决策模型协议兼容声明（通用 systemone 或 chat 桥接）。"""

    endpoint_path: str = "/v1/systemone"
    max_questions: int = 64
    default_min_label_mass: float = 0.90
    fail_open: bool = True
    require_diagnostics: bool = False
    include_model_in_body: bool = True
    target_chat_model: str | None = None
    enable_thinking: bool = False


@dataclass(frozen=True)
class EmbeddingCompat:
    """向量模型协议兼容声明。"""

    endpoint_path: str = "/embeddings"
    dimensions: int | None = None
    max_batch_size: int = 64
    encoding_format: Literal["float", "base64"] = "float"


@dataclass(frozen=True)
class RerankCompat:
    """精排模型协议兼容声明。"""

    endpoint_path: str = "/v1/rerank"
    return_documents: bool = False
    fail_open: bool = True


@dataclass(frozen=True)
class ModelSpec:
    """Layer 3：具体模型档案，绑定 Provider 与 Wire API 协议族。"""

    id: str
    provider: str
    model_name: str
    kind: ModelKind
    api: str
    context_window: int = 128_000
    max_output_tokens: int = 16_384
    capabilities: dict[str, bool] = field(default_factory=dict)
    compat: dict[str, Any] = field(default_factory=dict)
    cost_per_million_input: float = 0.0
    cost_per_million_output: float = 0.0


@dataclass(frozen=True)
class SlotBinding:
    """逻辑槽位路由绑定，支持 primary + fallbacks 降级链。"""

    slot: str
    kind: ModelKind
    primary: str
    fallbacks: tuple[str, ...] = ()
    fail_open: bool = False


@dataclass(frozen=True)
class LlmKitConfig:
    """agent-llm 完整声明式配置快照。"""

    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    models: dict[str, ModelSpec] = field(default_factory=dict)
    slots: dict[str, SlotBinding] = field(default_factory=dict)


@dataclass(frozen=True)
class LlmContentBlock:
    """与 agent-protocol Canonical ContentBlock 同构的轻量内部块模型（支持多模态）。"""

    type: Literal["text", "thinking", "tool_call", "tool_result", "image", "audio", "file"]
    text: str = ""
    thinking: str = ""
    signature: str | None = None
    call_id: str = ""
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    content: str = ""
    is_error: bool = False
    url: str | None = None
    base64: str | None = None
    mime_type: str = "image/png"
    filename: str | None = None
    audio_format: str | None = None


@dataclass(frozen=True)
class LlmMessage:
    """统一对话消息结构（支持跨模型无缝转换）。"""

    role: MessageRole
    blocks: tuple[LlmContentBlock, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def text(cls, role: MessageRole, content: str, *, metadata: dict[str, Any] | None = None) -> LlmMessage:
        """便捷构造单文本块消息。"""
        return cls(
            role=role,
            blocks=(LlmContentBlock(type="text", text=content),),
            metadata=dict(metadata or {}),
        )

    def plain_text(self) -> str:
        """提取所有文本块拼接内容。"""
        return "".join(b.text for b in self.blocks if b.type == "text")


@dataclass(frozen=True)
class ToolCall:
    """统一工具调用请求。"""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""


@dataclass(frozen=True)
class TokenUsage:
    """单次模型调用 Token 用量统计（含前缀缓存命中）。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def cache_hit_pct(self) -> float | None:
        """计算前缀缓存命中百分比。"""
        if self.prompt_tokens <= 0:
            return None
        return round(min(100.0, (self.cached_tokens / self.prompt_tokens) * 100.0), 2)


@dataclass(frozen=True)
class ChatOptions:
    """对话推理请求参数。"""

    enable_thinking: bool | None = None
    preserve_thinking: bool | None = None
    reasoning_effort: str | None = None
    thinking_budget_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    presence_penalty: float | None = None
    max_tokens: int | None = None
    stop: Sequence[str] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    clear_thinking: bool | None = None
    unsupported_param_policy: UnsupportedParamPolicy | None = None
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatStreamChunk:
    """对话流式增量事件。"""

    kind: Literal["thinking_delta", "content_delta", "tool_call_delta", "done"]
    delta: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    latency_ms: int = 0
    thinking_signature: str | None = None
    thought_signatures: dict[str, str] = field(default_factory=dict)

    @property
    def normalized_finish_reason(self) -> NormalizedFinishReason:
        """返回跨协议统一的标准化结束原因。"""
        return normalize_finish_reason(self.finish_reason, has_tool_calls=bool(self.tool_calls))


@dataclass(frozen=True)
class ChatResponse:
    """对话非流式完整响应。"""

    content: str
    thinking: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = "stop"
    model: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: int = 0
    thinking_signature: str | None = None
    thought_signatures: dict[str, str] = field(default_factory=dict)
    api: str = ""
    diagnostics: tuple[str, ...] = ()

    @property
    def normalized_finish_reason(self) -> NormalizedFinishReason:
        """返回跨协议统一的标准化结束原因。"""
        return normalize_finish_reason(self.finish_reason, has_tool_calls=bool(self.tool_calls))

    def to_assistant_message(
        self,
        *,
        model_name: str | None = None,
        api: str | None = None,
    ) -> LlmMessage:
        """将响应转化为带来源元数据的标准 LlmMessage，用于多轮对话与跨模型安全重放。"""
        blocks: list[LlmContentBlock] = []
        if self.thinking or self.thinking_signature:
            blocks.append(
                LlmContentBlock(
                    type="thinking",
                    thinking=self.thinking,
                    signature=self.thinking_signature,
                )
            )
        if self.content:
            blocks.append(LlmContentBlock(type="text", text=self.content))
        for tc in self.tool_calls:
            blocks.append(
                LlmContentBlock(
                    type="tool_call",
                    call_id=tc.id,
                    name=tc.name,
                    arguments=dict(tc.arguments),
                    signature=self.thought_signatures.get(tc.id),
                )
            )
        if not blocks:
            blocks.append(LlmContentBlock(type="text", text=""))
        metadata: dict[str, Any] = {}
        eff_model = model_name or self.model
        eff_api = api or self.api
        if eff_model:
            metadata["source_model"] = eff_model
        if eff_api:
            metadata["source_api"] = eff_api
        if self.thought_signatures:
            metadata["thought_signatures"] = dict(self.thought_signatures)
        return LlmMessage(role="assistant", blocks=tuple(blocks), metadata=metadata)


@dataclass(frozen=True)
class DecisionQuestion:
    """System 1 通用评估问题定义（choice / noul / score）。"""

    type: Literal["choice", "noul", "score"]
    instructions: str
    criteria: dict[str, str] | list[str] | None = None


@dataclass(frozen=True)
class DecisionDiagnostics:
    """System 1 概率诊断质检信息（第三方端点未返回时 diagnostics_available=False）。"""

    diagnostics_available: bool = False
    label_mass: float = 0.0
    argmax_is_label: bool = False
    healthy: bool = True


@dataclass(frozen=True)
class DecisionAnswer:
    """System 1 单题校准概率结果。"""

    name: str
    qtype: Literal["choice", "noul", "score"]
    choice: str | None = None
    noul: float | None = None
    score: float | None = None
    confidence: float = 0.0
    probabilities: dict[str, float] = field(default_factory=dict)
    legend: dict[str, str] = field(default_factory=dict)
    diagnostics: DecisionDiagnostics = field(default_factory=DecisionDiagnostics)
    uncertain: bool = True
    native_probability: bool = True


@dataclass(frozen=True)
class DecisionResult:
    """System 1 单次评估请求汇总。"""

    ok: bool
    answers: dict[str, DecisionAnswer] = field(default_factory=dict)
    input_tokens: int = 0
    latency_ms: int = 0
    error_code: str = ""
    model: str = ""
    native_probability: bool = True

    def get(self, name: str) -> DecisionAnswer | None:
        """便捷获取指定题目的评估结果。"""
        return self.answers.get(name)


@dataclass(frozen=True)
class EmbeddingResult:
    """向量生成统一返回结构。"""

    ok: bool
    vectors: tuple[tuple[float, ...], ...] = ()
    model: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: int = 0
    error_code: str = ""


@dataclass(frozen=True)
class RerankItem:
    """单条重排结果项。"""

    index: int
    score: float
    document: str | None = None


@dataclass(frozen=True)
class RerankResult:
    """精排模型统一返回结构（Fail-Open 时 fallback_used=True）。"""

    ok: bool
    items: tuple[RerankItem, ...] = ()
    model: str = ""
    latency_ms: int = 0
    error_code: str = ""
    fallback_used: bool = False


@dataclass(frozen=True)
class PingResult:
    """模型端点 `/models` 只读探活返回结构（Fail-Open，绝不回传凭据）。"""

    ok: bool
    model: str = ""
    models: tuple[str, ...] = ()
    model_available: bool = False
    latency_ms: int = 0
    error_code: str = ""


def coerce_llm_message(item: LlmMessage | Mapping[str, Any] | Any) -> LlmMessage:
    """将字典、agent-protocol CanonicalMessage 或 LlmMessage 统一归一化为 LlmMessage。"""
    if isinstance(item, LlmMessage):
        return item
    if isinstance(item, Mapping):
        role = str(item.get("role") or "user")
        blocks_raw = item.get("blocks")
        if isinstance(blocks_raw, (list, tuple)):
            blocks = tuple(_coerce_block(b) for b in blocks_raw)
        else:
            blocks_list: list[LlmContentBlock] = []
            thinking = item.get("thinking") or item.get("reasoning_content") or item.get("reasoning")
            if isinstance(thinking, str) and thinking:
                blocks_list.append(LlmContentBlock(type="thinking", thinking=thinking))
            content = item.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, Mapping):
                        ptype = str(part.get("type") or "")
                        if ptype == "text":
                            blocks_list.append(LlmContentBlock(type="text", text=str(part.get("text") or "")))
                        elif ptype == "image_url":
                            img_obj = part.get("image_url")
                            url = img_obj.get("url") if isinstance(img_obj, Mapping) else None
                            if isinstance(url, str) and url:
                                blocks_list.append(LlmContentBlock(type="image", url=url))
                        elif ptype == "input_audio":
                            aud = part.get("input_audio")
                            if isinstance(aud, Mapping):
                                blocks_list.append(
                                    LlmContentBlock(
                                        type="audio",
                                        base64=aud.get("data"),
                                        audio_format=str(aud.get("format") or "wav"),
                                        mime_type=f"audio/{aud.get('format') or 'wav'}",
                                    )
                                )
                        elif ptype == "file":
                            fobj = part.get("file")
                            if isinstance(fobj, Mapping):
                                raw_fdata = fobj.get("file_data")
                                b64_val: str | None = str(raw_fdata) if raw_fdata else None
                                mime_val = str(fobj.get("mime_type") or "application/pdf")
                                if b64_val and b64_val.startswith("data:") and ";base64," in b64_val:
                                    header, b64_payload = b64_val.split(";base64,", 1)
                                    parsed_mime = header[5:].strip()
                                    if parsed_mime:
                                        mime_val = parsed_mime
                                    b64_val = b64_payload
                                blocks_list.append(
                                    LlmContentBlock(
                                        type="file",
                                        url=str(fobj["file_url"]) if fobj.get("file_url") else None,
                                        base64=b64_val,
                                        filename=fobj.get("filename"),
                                        mime_type=mime_val,
                                    )
                                )
            elif isinstance(content, str) and content:
                if role == "tool":
                    blocks_list.append(
                        LlmContentBlock(
                            type="tool_result",
                            call_id=str(item.get("tool_call_id") or item.get("call_id") or ""),
                            name=str(item.get("name") or ""),
                            content=content,
                            is_error=bool(item.get("is_error", False)),
                        )
                    )
                else:
                    blocks_list.append(LlmContentBlock(type="text", text=content))
            tcs = item.get("tool_calls")
            if isinstance(tcs, (list, tuple)):
                for tc in tcs:
                    if isinstance(tc, Mapping):
                        raw_fn = tc.get("function")
                        fn: Mapping[str, Any] = raw_fn if isinstance(raw_fn, Mapping) else tc
                        raw_args = fn.get("arguments", {})
                        args_dict: dict[str, Any] = {}
                        if isinstance(raw_args, Mapping):
                            args_dict = dict(raw_args)
                        elif isinstance(raw_args, str) and raw_args.strip():
                            import json

                            try:
                                parsed = json.loads(raw_args)
                                args_dict = parsed if isinstance(parsed, dict) else {"_raw": raw_args}
                            except json.JSONDecodeError:
                                args_dict = {"_raw": raw_args}
                        blocks_list.append(
                            LlmContentBlock(
                                type="tool_call",
                                call_id=str(tc.get("id") or tc.get("call_id") or ""),
                                name=str(fn.get("name") or ""),
                                arguments=args_dict,
                            )
                        )
            blocks = tuple(blocks_list)
        return LlmMessage(
            role=role,  # type: ignore[arg-type]
            blocks=blocks,
            metadata=dict(item.get("metadata") or {}),
        )
    # 兼容 duck-typed CanonicalMessage 对象
    role_attr = str(getattr(item, "role", "user"))
    blocks_attr = getattr(item, "blocks", ()) or ()
    return LlmMessage(
        role=role_attr,  # type: ignore[arg-type]
        blocks=tuple(_coerce_block(b) for b in blocks_attr),
        metadata=dict(getattr(item, "metadata", {}) or {}),
    )


def _coerce_block(b: Any) -> LlmContentBlock:
    if isinstance(b, LlmContentBlock):
        return b
    if isinstance(b, Mapping):
        btype = str(b.get("type") or "text")
        return LlmContentBlock(
            type=btype,  # type: ignore[arg-type]
            text=str(b.get("text") or ""),
            thinking=str(b.get("thinking") or ""),
            signature=b.get("signature"),
            call_id=str(b.get("call_id") or b.get("callId") or ""),
            name=str(b.get("name") or ""),
            arguments=dict(b.get("arguments") or {}),
            content=str(b.get("content") or ""),
            is_error=bool(b.get("is_error") if "is_error" in b else b.get("isError", False)),
            url=b.get("url"),
            base64=b.get("base64"),
            mime_type=str(b.get("mime_type") or b.get("mimeType") or "image/png"),
            filename=b.get("filename"),
            audio_format=b.get("audio_format") or b.get("audioFormat"),
        )
    btype = str(getattr(b, "type", "text"))
    return LlmContentBlock(
        type=btype,  # type: ignore[arg-type]
        text=str(getattr(b, "text", "")),
        thinking=str(getattr(b, "thinking", "")),
        signature=getattr(b, "signature", None),
        call_id=str(getattr(b, "call_id", "")),
        name=str(getattr(b, "name", "")),
        arguments=dict(getattr(b, "arguments", {}) or {}),
        content=str(getattr(b, "content", "")),
        is_error=bool(getattr(b, "is_error", False)),
        url=getattr(b, "url", None),
        base64=getattr(b, "base64", None),
        mime_type=str(getattr(b, "mime_type", "image/png")),
        filename=getattr(b, "filename", None),
        audio_format=getattr(b, "audio_format", None),
    )
