"""声明式模型能力注册表：统一管理窗口上限、思考开关协议、推理兜底策略与多模态能力。"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

ThinkingToggle = Literal[
    "none",
    "deepseek_thinking",
    "qwen_chat_template",
    "openai_effort",
    "anthropic_budget",
    "gemini_budget",
]
ReasoningField = Literal["reasoning_content", "reasoning", "both"]
WindowSource = Literal["measured", "probed", "typical"]
MatchKind = Literal["exact", "prefix"]
Modality = Literal["text", "image", "audio", "file"]

#: 未命中任何精确窗口行时的保守默认值，避免触发上下文溢出或延误压缩
DEFAULT_CONTEXT_WINDOW = 32_000
DEFAULT_THINKING_TOGGLE: ThinkingToggle = "none"
DEFAULT_REASONING_FIELD: ReasoningField = "both"
DEFAULT_REASONING_FALLBACK = False
DEFAULT_INPUT_MODALITIES: frozenset[Modality] = frozenset({"text"})

#: 已知由 thinking_extra_body 接管的私有参数键，禁止在通用配置中手写以防配置漂移
THINKING_EXTRA_BODY_KEYS: frozenset[str] = frozenset({"thinking", "chat_template_kwargs"})


@dataclass(frozen=True)
class ModelCapability:
    """能力表的一行声明；字段为 `None` 时向上层前缀行或保守默认值回落。"""

    match: str
    kind: MatchKind
    context_window: int | None = None
    window_source: WindowSource | None = None
    max_output_tokens: int | None = None
    thinking_toggle: ThinkingToggle | None = None
    reasoning_field: ReasoningField | None = None
    reasoning_fallback_into_content: bool | None = None
    input_modalities: frozenset[Modality] | None = None
    supports_tools: bool | None = None
    supports_prefix_cache: bool | None = None
    known_defects: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedCapability:
    """按模型名解析出的完整能力画像。"""

    thinking_toggle: ThinkingToggle
    reasoning_field: ReasoningField
    reasoning_fallback_into_content: bool
    input_modalities: frozenset[Modality]
    supports_tools: bool
    supports_prefix_cache: bool
    known_defects: tuple[str, ...]
    matched: tuple[str, ...]
    context_window: int
    window_source: WindowSource | None = None
    max_output_tokens: int | None = None


def normalize_model_name(model_name: str | None) -> str:
    """归一化模型名称（剥离常见 `org/model` 厂商前缀、去首尾空白并转小写）。"""
    cleaned = (model_name or "").strip().lower()
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1].strip()
    return cleaned


#: 内置公开模型家族与主流公开型号能力表（宿主可通过 ModelCapabilityRegistry.register 覆盖或追加私有部署事实）。
DEFAULT_MODEL_CAPABILITIES: tuple[ModelCapability, ...] = (
    # ---- 家族前缀行 ----
    ModelCapability(
        match="deepseek",
        kind="prefix",
        thinking_toggle="deepseek_thinking",
        reasoning_field="reasoning_content",
        reasoning_fallback_into_content=True,
        input_modalities=frozenset({"text"}),
        supports_tools=True,
        supports_prefix_cache=True,
    ),
    ModelCapability(
        match="qwen",
        kind="prefix",
        thinking_toggle="qwen_chat_template",
        reasoning_field="reasoning_content",
        reasoning_fallback_into_content=False,
        input_modalities=frozenset({"text"}),
        supports_tools=True,
        supports_prefix_cache=True,
    ),
    ModelCapability(
        match="claude",
        kind="prefix",
        thinking_toggle="anthropic_budget",
        reasoning_field="both",
        reasoning_fallback_into_content=False,
        input_modalities=frozenset({"text", "image", "file"}),
        supports_tools=True,
        supports_prefix_cache=True,
    ),
    ModelCapability(
        match="gemini",
        kind="prefix",
        thinking_toggle="gemini_budget",
        reasoning_field="both",
        reasoning_fallback_into_content=False,
        input_modalities=frozenset({"text", "image", "audio", "file"}),
        supports_tools=True,
        supports_prefix_cache=True,
    ),
    ModelCapability(
        match="gpt-4o",
        kind="prefix",
        thinking_toggle="none",
        input_modalities=frozenset({"text", "image"}),
        supports_tools=True,
        supports_prefix_cache=True,
    ),
    ModelCapability(
        match="gpt-5",
        kind="prefix",
        thinking_toggle="openai_effort",
        input_modalities=frozenset({"text", "image", "file"}),
        supports_tools=True,
        supports_prefix_cache=True,
    ),
    ModelCapability(
        match="o1",
        kind="prefix",
        thinking_toggle="openai_effort",
        input_modalities=frozenset({"text", "image"}),
        supports_tools=True,
    ),
    ModelCapability(
        match="o3",
        kind="prefix",
        thinking_toggle="openai_effort",
        input_modalities=frozenset({"text", "image", "file"}),
        supports_tools=True,
        supports_prefix_cache=True,
    ),
    ModelCapability(
        match="o4",
        kind="prefix",
        thinking_toggle="openai_effort",
        input_modalities=frozenset({"text", "image", "file"}),
        supports_tools=True,
        supports_prefix_cache=True,
    ),
    # ---- 公开典型型号精确行 ----
    ModelCapability(
        match="deepseek-chat",
        kind="exact",
        context_window=128_000,
        window_source="typical",
    ),
    ModelCapability(
        match="deepseek-reasoner",
        kind="exact",
        context_window=128_000,
        window_source="typical",
        known_defects=("answer_in_reasoning",),
    ),
    ModelCapability(
        match="qwen2.5-32b",
        kind="exact",
        context_window=32_000,
        window_source="typical",
    ),
    ModelCapability(
        match="qwen-vl",
        kind="prefix",
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelCapability(
        match="qwen2.5-vl",
        kind="prefix",
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelCapability(
        match="qwen3-vl",
        kind="prefix",
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelCapability(
        match="gpt-4o",
        kind="exact",
        context_window=128_000,
        window_source="typical",
    ),
    ModelCapability(
        match="gpt-4o-mini",
        kind="exact",
        context_window=128_000,
        window_source="typical",
    ),
    ModelCapability(
        match="claude-sonnet-4-5",
        kind="exact",
        context_window=200_000,
        window_source="typical",
    ),
    ModelCapability(
        match="gemini-2.5-pro",
        kind="exact",
        context_window=1_000_000,
        window_source="typical",
    ),
    ModelCapability(
        match="gemini-2.5-flash",
        kind="exact",
        context_window=1_000_000,
        window_source="typical",
    ),
)


class ModelCapabilityRegistry:
    """可扩展的声明式模型能力注册表（精确行 > 更长前缀 > 保守默认值）。"""

    def __init__(self, rows: Sequence[ModelCapability] = DEFAULT_MODEL_CAPABILITIES) -> None:
        self._rows: list[ModelCapability] = [
            ModelCapability(
                match=normalize_model_name(r.match),
                kind=r.kind,
                context_window=r.context_window,
                window_source=r.window_source,
                max_output_tokens=r.max_output_tokens,
                thinking_toggle=r.thinking_toggle,
                reasoning_field=r.reasoning_field,
                reasoning_fallback_into_content=r.reasoning_fallback_into_content,
                input_modalities=r.input_modalities,
                supports_tools=r.supports_tools,
                supports_prefix_cache=r.supports_prefix_cache,
                known_defects=r.known_defects,
            )
            for r in rows
        ]

    def register(self, capability: ModelCapability) -> None:
        """注册或覆盖同 `(kind, match)` 的能力声明行。"""
        norm_match = normalize_model_name(capability.match)
        normalized = ModelCapability(
            match=norm_match,
            kind=capability.kind,
            context_window=capability.context_window,
            window_source=capability.window_source,
            max_output_tokens=capability.max_output_tokens,
            thinking_toggle=capability.thinking_toggle,
            reasoning_field=capability.reasoning_field,
            reasoning_fallback_into_content=capability.reasoning_fallback_into_content,
            input_modalities=capability.input_modalities,
            supports_tools=capability.supports_tools,
            supports_prefix_cache=capability.supports_prefix_cache,
            known_defects=capability.known_defects,
        )
        # 移除旧的同键行，保证后注册的事实行优先生效
        self._rows = [
            r for r in self._rows if not (r.kind == normalized.kind and r.match == normalized.match)
        ]
        self._rows.append(normalized)

    def with_overrides(self, rows: Sequence[ModelCapability]) -> ModelCapabilityRegistry:
        """基于当前注册表派生带覆盖行的新实例（不修改原实例）。"""
        clone = ModelCapabilityRegistry(self._rows)
        for row in rows:
            clone.register(row)
        return clone

    def resolve(self, model_name: str | None) -> ResolvedCapability:
        """按模型名逐字段解析行为能力与精确上下文窗口。"""
        name = normalize_model_name(model_name)
        exact = [r for r in self._rows if r.kind == "exact" and r.match == name]
        prefixes = sorted(
            (r for r in self._rows if r.kind == "prefix" and r.match and name.startswith(r.match)),
            key=lambda r: len(r.match),
            reverse=True,
        )
        chain = [*exact, *prefixes]

        def _pick(attr: str, default: Any) -> Any:
            for row in chain:
                val = getattr(row, attr)
                if val is not None:
                    return val
            return default

        defects: list[str] = []
        for row in chain:
            for d in row.known_defects:
                if d not in defects:
                    defects.append(d)

        # 上下文窗口严格只认精确行，避免不同后缀变体被前缀误放大
        ctx_window = DEFAULT_CONTEXT_WINDOW
        win_source: WindowSource | None = None
        for row in exact:
            if row.context_window is not None:
                ctx_window = row.context_window
                win_source = row.window_source
                break

        return ResolvedCapability(
            thinking_toggle=_pick("thinking_toggle", DEFAULT_THINKING_TOGGLE),
            reasoning_field=_pick("reasoning_field", DEFAULT_REASONING_FIELD),
            reasoning_fallback_into_content=_pick("reasoning_fallback_into_content", DEFAULT_REASONING_FALLBACK),
            input_modalities=_pick("input_modalities", DEFAULT_INPUT_MODALITIES),
            supports_tools=_pick("supports_tools", True),
            supports_prefix_cache=_pick("supports_prefix_cache", False),
            known_defects=tuple(defects),
            matched=tuple(f"{r.kind}:{r.match}" for r in chain),
            context_window=ctx_window,
            window_source=win_source,
            max_output_tokens=_pick("max_output_tokens", None),
        )

    def context_window_for(self, model_name: str | None) -> int:
        """查询精确上下文窗口；未命中任何精确行时返回保守 32K。"""
        return self.resolve(model_name).context_window

    def has_window_row(self, model_name: str | None) -> bool:
        """判断指定模型是否已登记精确上下文窗口。"""
        name = normalize_model_name(model_name)
        return any(
            r.kind == "exact" and r.context_window is not None and r.match == name
            for r in self._rows
        )

    def thinking_extra_body(self, model_name: str | None, enabled: bool) -> dict[str, Any]:
        """将思考开关语义翻译为 OpenAI 兼容网关的私有请求体字段；未知家族返回空字典不瞎猜。"""
        toggle = self.resolve(model_name).thinking_toggle
        if toggle == "deepseek_thinking":
            return {"thinking": {"type": "enabled" if enabled else "disabled"}}
        if toggle == "qwen_chat_template":
            return {"chat_template_kwargs": {"enable_thinking": bool(enabled)}}
        logger.info(
            "[agent-llm] 模型 %r 思考协议为 %s，未附加 OpenAI 私有思考字段 (enabled=%s)",
            model_name,
            toggle,
            enabled,
        )
        return {}


def strip_thinking_keys(
    extra_body: Mapping[str, Any] | None,
    *,
    source: str = "extra_params",
) -> dict[str, Any]:
    """从通用 extra_body/extra_params 中剔除思考开关键，防止配置与模型能力表漂移冲突。"""
    if not extra_body:
        return {}
    kept = {str(k): v for k, v in extra_body.items() if k not in THINKING_EXTRA_BODY_KEYS}
    dropped = sorted(set(extra_body.keys()) - set(kept.keys()))
    if dropped:
        logger.warning(
            "[agent-llm] %s 中包含由能力表统一接管的思考开关键 %s，已自动忽略防漂移",
            source,
            dropped,
        )
    return kept


#: 全局默认模型能力注册表实例
DEFAULT_CAPABILITY_REGISTRY = ModelCapabilityRegistry()


def capability_for(model_name: str | None) -> ResolvedCapability:
    """使用全局默认注册表解析模型能力。"""
    return DEFAULT_CAPABILITY_REGISTRY.resolve(model_name)


def context_window_for(model_name: str | None) -> int:
    """使用全局默认注册表查询模型精确上下文窗口。"""
    return DEFAULT_CAPABILITY_REGISTRY.context_window_for(model_name)


def has_window_row(model_name: str | None) -> bool:
    """使用全局默认注册表检查模型是否已登记精确窗口。"""
    return DEFAULT_CAPABILITY_REGISTRY.has_window_row(model_name)


def thinking_extra_body(model_name: str | None, enabled: bool) -> dict[str, Any]:
    """使用全局默认注册表生成思考开关私有参数。"""
    return DEFAULT_CAPABILITY_REGISTRY.thinking_extra_body(model_name, enabled)
