"""声明式模型能力注册表：唯一模型画像真相源（4 层确定性叠加、窗口上限与思考/兼容契约）。"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

logger = logging.getLogger(__name__)

ThinkingToggle = Literal[
    "none",
    "deepseek_thinking",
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
]
ReasoningField = Literal["reasoning_content", "reasoning", "both"]
WindowSource = Literal["explicit", "measured", "probed", "typical"]
MatchKind = Literal["exact", "prefix", "wildcard"]
Modality = Literal["text", "image", "audio", "file"]

#: 未命中任何精确窗口行时的保守默认值，避免触发上下文溢出或延误压缩
DEFAULT_CONTEXT_WINDOW = 32_000
DEFAULT_THINKING_TOGGLE: ThinkingToggle = "none"
VALID_THINKING_TOGGLES: frozenset[str] = frozenset(
    {
        "none",
        "deepseek_thinking",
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
    }
)
DEFAULT_REASONING_FIELD: ReasoningField = "both"
DEFAULT_REASONING_FALLBACK = False
DEFAULT_INPUT_MODALITIES: frozenset[Modality] = frozenset({"text"})

#: 已知由能力表与请求装配管线统一接管的思考开关/预算参数键，禁止在 extra_params 中手写以防配置漂移
THINKING_EXTRA_BODY_KEYS: frozenset[str] = frozenset(
    {
        "thinking",
        "chat_template_kwargs",
        "enable_thinking",
        "thinking_budget",
        "thinking_token_budget",
        "reasoning_split",
        "think",
        "reasoning",
        "reasoning_effort",
    }
)


@dataclass(frozen=True)
class ModelCapability:
    """能力表的一行声明；字段为 `None` 时向上层规则或保守默认值回落。"""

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
    provider_preset: str | None = None
    compat: Mapping[str, Any] | None = None
    transform_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedCapability:
    """按模型名与网关预设四层叠加解析出的完整能力与兼容画像。"""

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
    provider_preset: str = "generic"
    compat: Mapping[str, Any] = field(default_factory=dict)
    transform_names: tuple[str, ...] = ()


def normalize_model_name(model_name: str | None) -> str:
    """归一化模型名称（剥离常见 `org/model` 厂商前缀、去首尾空白并转小写）。"""
    cleaned = (model_name or "").strip().lower()
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1].strip()
    return cleaned


def _normalize_row(r: ModelCapability) -> ModelCapability:
    norm_match = "*" if r.kind == "wildcard" else normalize_model_name(r.match)
    norm_preset = r.provider_preset.strip().lower() if r.provider_preset else None
    return ModelCapability(
        match=norm_match,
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
        provider_preset=norm_preset,
        compat=dict(r.compat) if r.compat else None,
        transform_names=tuple(r.transform_names),
    )


#: 内置公开模型家族、主流型号及网关组合特化能力表（严守 C21：qwen 通用坚守 reasoning_content）。
DEFAULT_MODEL_CAPABILITIES: tuple[ModelCapability, ...] = (
    # ---- 1. 国际主流模型家族前缀 ----
    ModelCapability(
        match="deepseek",
        kind="prefix",
        thinking_toggle="deepseek_thinking",
        reasoning_field="reasoning_content",
        reasoning_fallback_into_content=True,
        input_modalities=frozenset({"text"}),
        supports_tools=True,
        supports_prefix_cache=True,
        compat={
            "flatten_text_content_list": True,
            "requires_reasoning_content_in_tool_loop": True,
        },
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
        match="qwq",
        kind="prefix",
        thinking_toggle="qwen_chat_template",
        reasoning_field="reasoning_content",
        reasoning_fallback_into_content=False,
        input_modalities=frozenset({"text"}),
        supports_tools=True,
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
        compat={
            "cache_strategy": "anthropic_cache_control",
            "mutually_exclusive_temp_top_p": True,
            "supports_temperature_with_thinking": False,
        },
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
        match="gpt-4.1",
        kind="prefix",
        thinking_toggle="none",
        input_modalities=frozenset({"text", "image", "file"}),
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
        compat={
            "max_tokens_field": "max_completion_tokens",
            "supports_developer_role": True,
            "supports_top_k": False,
            "supports_temperature_with_thinking": False,
        },
    ),
    ModelCapability(
        match="o1",
        kind="prefix",
        thinking_toggle="openai_effort",
        input_modalities=frozenset({"text", "image"}),
        supports_tools=True,
        compat={
            "max_tokens_field": "max_completion_tokens",
            "supports_developer_role": True,
            "supports_top_k": False,
            "supports_temperature_with_thinking": False,
            "supports_presence_penalty": False,
        },
    ),
    ModelCapability(
        match="o3",
        kind="prefix",
        thinking_toggle="openai_effort",
        input_modalities=frozenset({"text", "image", "file"}),
        supports_tools=True,
        supports_prefix_cache=True,
        compat={
            "max_tokens_field": "max_completion_tokens",
            "supports_developer_role": True,
            "supports_top_k": False,
            "supports_temperature_with_thinking": False,
            "supports_presence_penalty": False,
        },
    ),
    ModelCapability(
        match="o4",
        kind="prefix",
        thinking_toggle="openai_effort",
        input_modalities=frozenset({"text", "image", "file"}),
        supports_tools=True,
        supports_prefix_cache=True,
        compat={
            "max_tokens_field": "max_completion_tokens",
            "supports_developer_role": True,
            "supports_top_k": False,
            "supports_temperature_with_thinking": False,
            "supports_presence_penalty": False,
        },
    ),
    # ---- 2. 国内主流模型家族前缀 ----
    ModelCapability(
        match="glm",
        kind="prefix",
        thinking_toggle="zai",
        reasoning_field="reasoning_content",
        reasoning_fallback_into_content=False,
        input_modalities=frozenset({"text"}),
        supports_tools=True,
        supports_prefix_cache=True,
        compat={
            "max_tokens_field": "max_tokens",
            "flatten_text_content_list": True,
            "requires_reasoning_content_in_tool_loop": True,
            "min_temperature": 0.01,
            "zai_tool_stream": True,
        },
        transform_names=("glm_disable_thinking_fallback",),
    ),
    ModelCapability(
        match="kimi",
        kind="prefix",
        thinking_toggle="zai",
        reasoning_field="reasoning_content",
        reasoning_fallback_into_content=False,
        input_modalities=frozenset({"text"}),
        supports_tools=True,
        supports_prefix_cache=True,
        compat={
            "flatten_text_content_list": True,
            "requires_reasoning_content_in_tool_loop": True,
        },
        transform_names=("kimi_named_tool_choice",),
    ),
    ModelCapability(
        match="moonshot",
        kind="prefix",
        thinking_toggle="none",
        reasoning_field="reasoning_content",
        input_modalities=frozenset({"text"}),
        supports_tools=True,
        compat={"flatten_text_content_list": True},
    ),
    ModelCapability(
        match="minimax",
        kind="prefix",
        thinking_toggle="minimax",
        reasoning_field="reasoning_content",
        input_modalities=frozenset({"text"}),
        supports_tools=True,
        supports_prefix_cache=True,
        compat={
            "min_temperature": 0.01,
            "drop_cache_control": False,
        },
    ),
    ModelCapability(
        match="doubao",
        kind="prefix",
        thinking_toggle="volcengine",
        reasoning_field="reasoning_content",
        input_modalities=frozenset({"text"}),
        supports_tools=True,
        supports_prefix_cache=True,
    ),
    # ---- 3. 多模态子家族前缀 ----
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
        match="glm-4.6v",
        kind="prefix",
        input_modalities=frozenset({"text", "image", "file"}),
        compat={"flatten_text_content_list": False},
    ),
    ModelCapability(
        match="glm-4v",
        kind="prefix",
        input_modalities=frozenset({"text", "image"}),
        compat={"flatten_text_content_list": False},
    ),
    ModelCapability(
        match="kimi-k2.5",
        kind="prefix",
        input_modalities=frozenset({"text", "image", "file"}),
        compat={"flatten_text_content_list": False},
    ),
    # ---- 4. 公开典型型号精确行（精确窗口上限） ----
    ModelCapability(
        match="deepseek-chat",
        kind="exact",
        context_window=128_000,
        max_output_tokens=8_192,
        window_source="typical",
    ),
    ModelCapability(
        match="deepseek-reasoner",
        kind="exact",
        context_window=128_000,
        max_output_tokens=64_000,
        window_source="typical",
        known_defects=("answer_in_reasoning",),
    ),
    ModelCapability(
        match="deepseek-v3",
        kind="exact",
        context_window=128_000,
        max_output_tokens=8_192,
        window_source="typical",
    ),
    ModelCapability(
        match="deepseek-r1",
        kind="exact",
        context_window=128_000,
        max_output_tokens=64_000,
        window_source="typical",
    ),
    ModelCapability(
        match="qwen2.5-32b",
        kind="exact",
        context_window=32_000,
        window_source="typical",
    ),
    ModelCapability(
        match="qwen2.5-72b",
        kind="exact",
        context_window=128_000,
        window_source="typical",
    ),
    ModelCapability(
        match="qwen3-32b",
        kind="exact",
        context_window=128_000,
        max_output_tokens=16_384,
        window_source="typical",
    ),
    ModelCapability(
        match="qwen3-235b-a22b",
        kind="exact",
        context_window=128_000,
        max_output_tokens=16_384,
        window_source="typical",
    ),
    ModelCapability(
        match="qwen-max",
        kind="exact",
        context_window=32_000,
        max_output_tokens=8_192,
        window_source="typical",
    ),
    ModelCapability(
        match="qwen-plus",
        kind="exact",
        context_window=128_000,
        max_output_tokens=16_384,
        window_source="typical",
    ),
    ModelCapability(
        match="qwen-turbo",
        kind="exact",
        context_window=1_000_000,
        max_output_tokens=16_384,
        window_source="typical",
    ),
    ModelCapability(
        match="glm-4.5",
        kind="exact",
        context_window=128_000,
        max_output_tokens=16_384,
        window_source="typical",
    ),
    ModelCapability(
        match="glm-4.7",
        kind="exact",
        context_window=200_000,
        max_output_tokens=64_000,
        window_source="typical",
    ),
    ModelCapability(
        match="glm-5",
        kind="exact",
        context_window=200_000,
        max_output_tokens=64_000,
        window_source="typical",
        known_defects=("thinking_cannot_disable",),
    ),
    ModelCapability(
        match="kimi-k2",
        kind="exact",
        context_window=128_000,
        max_output_tokens=16_384,
        window_source="typical",
    ),
    ModelCapability(
        match="kimi-k2-thinking",
        kind="exact",
        context_window=256_000,
        max_output_tokens=64_000,
        window_source="typical",
        known_defects=("thinking_always_on",),
    ),
    ModelCapability(
        match="kimi-k2.5",
        kind="exact",
        context_window=256_000,
        max_output_tokens=64_000,
        window_source="typical",
    ),
    ModelCapability(
        match="minimax-m2",
        kind="exact",
        context_window=200_000,
        max_output_tokens=32_768,
        window_source="typical",
    ),
    ModelCapability(
        match="minimax-m2.5",
        kind="exact",
        context_window=200_000,
        max_output_tokens=32_768,
        window_source="typical",
    ),
    ModelCapability(
        match="doubao-seed-1-6",
        kind="exact",
        context_window=256_000,
        max_output_tokens=32_768,
        window_source="typical",
    ),
    ModelCapability(
        match="gpt-4o",
        kind="exact",
        context_window=128_000,
        max_output_tokens=16_384,
        window_source="typical",
    ),
    ModelCapability(
        match="gpt-4o-mini",
        kind="exact",
        context_window=128_000,
        max_output_tokens=16_384,
        window_source="typical",
    ),
    ModelCapability(
        match="gpt-4.1",
        kind="exact",
        context_window=1_000_000,
        max_output_tokens=32_768,
        window_source="typical",
    ),
    ModelCapability(
        match="gpt-5",
        kind="exact",
        context_window=400_000,
        max_output_tokens=128_000,
        window_source="typical",
    ),
    ModelCapability(
        match="o3",
        kind="exact",
        context_window=200_000,
        max_output_tokens=100_000,
        window_source="typical",
    ),
    ModelCapability(
        match="o4-mini",
        kind="exact",
        context_window=200_000,
        max_output_tokens=100_000,
        window_source="typical",
    ),
    ModelCapability(
        match="claude-3-7-sonnet",
        kind="exact",
        context_window=200_000,
        max_output_tokens=64_000,
        window_source="typical",
    ),
    ModelCapability(
        match="claude-sonnet-4-5",
        kind="exact",
        context_window=200_000,
        max_output_tokens=64_000,
        window_source="typical",
    ),
    ModelCapability(
        match="claude-opus-4-5",
        kind="exact",
        context_window=200_000,
        max_output_tokens=64_000,
        window_source="typical",
    ),
    ModelCapability(
        match="claude-opus-4-6",
        kind="exact",
        context_window=200_000,
        max_output_tokens=128_000,
        window_source="typical",
    ),
    ModelCapability(
        match="gemini-2.5-pro",
        kind="exact",
        context_window=1_000_000,
        max_output_tokens=65_536,
        window_source="typical",
    ),
    ModelCapability(
        match="gemini-2.5-flash",
        kind="exact",
        context_window=1_000_000,
        max_output_tokens=65_536,
        window_source="typical",
    ),
    ModelCapability(
        match="gemini-3-pro",
        kind="exact",
        context_window=1_000_000,
        max_output_tokens=65_536,
        window_source="typical",
        compat={"uses_thinking_level": True},
    ),
    ModelCapability(
        match="gemini-3-flash",
        kind="exact",
        context_window=1_000_000,
        max_output_tokens=65_536,
        window_source="typical",
        compat={"uses_thinking_level": True},
    ),
    # ---- 5. 网关 × 模型组合特化与网关通配行（第 3 层叠加） ----
    ModelCapability(
        match="qwen",
        kind="prefix",
        provider_preset="dashscope",
        thinking_toggle="dashscope",
        reasoning_field="reasoning_content",
        compat={
            "thinking_control": "dashscope",
            "thinking_budget_field": "thinking_budget",
            "drop_cache_control": False,
        },
    ),
    ModelCapability(
        match="qwen",
        kind="prefix",
        provider_preset="vllm",
        thinking_toggle="qwen_chat_template",
        reasoning_field="reasoning_content",
        compat={
            "thinking_control": "qwen_chat_template",
            "thinking_budget_field": "thinking_token_budget",
        },
    ),
    ModelCapability(
        match="qwen",
        kind="prefix",
        provider_preset="sglang",
        thinking_toggle="qwen_chat_template",
        reasoning_field="reasoning_content",
        compat={
            "thinking_control": "qwen_chat_template",
            "thinking_budget_field": "thinking_budget",
        },
    ),
    ModelCapability(
        match="*",
        kind="wildcard",
        provider_preset="openrouter",
        thinking_toggle="openrouter",
        reasoning_field="both",
        compat={"thinking_control": "openrouter"},
    ),
    ModelCapability(
        match="*",
        kind="wildcard",
        provider_preset="azure",
        transform_names=("azure_deployment_url",),
        compat={"supports_top_k": False},
    ),
    ModelCapability(
        match="*",
        kind="wildcard",
        provider_preset="openai",
        compat={"supports_top_k": False},
    ),
    ModelCapability(
        match="*",
        kind="wildcard",
        provider_preset="ollama",
        thinking_toggle="ollama",
        compat={"thinking_control": "ollama", "supports_usage_in_streaming": False},
    ),
)


class ModelCapabilityRegistry:
    """可扩展的唯一模型画像真相源（4 层叠加：协议基线 < 通用模型 < 网关×模型特化 < ModelSpec）。"""

    def __init__(self, rows: Sequence[ModelCapability] = DEFAULT_MODEL_CAPABILITIES) -> None:
        self._rows: list[ModelCapability] = [_normalize_row(r) for r in rows]

    def register(self, capability: ModelCapability) -> None:
        """注册或覆盖同 `(provider_preset, kind, match)` 的能力声明行。"""
        normalized = _normalize_row(capability)
        self._rows = [
            r
            for r in self._rows
            if not (
                r.provider_preset == normalized.provider_preset
                and r.kind == normalized.kind
                and r.match == normalized.match
            )
        ]
        self._rows.append(normalized)

    def with_overrides(self, rows: Sequence[ModelCapability]) -> ModelCapabilityRegistry:
        """基于当前注册表派生带覆盖行的新实例（不修改原实例）。"""
        clone = ModelCapabilityRegistry(self._rows)
        for row in rows:
            clone.register(row)
        return clone

    def resolve(
        self,
        model_name: str | None,
        *,
        provider_preset: str | None = None,
        preset_compat: Mapping[str, Any] | None = None,
        model_compat: Mapping[str, Any] | None = None,
        api: str | None = None,
        context_window_override: int | None = None,
        max_output_tokens_override: int | None = None,
    ) -> ResolvedCapability:
        """按四层确定性顺序解析模型能力与兼容开关。"""
        name = normalize_model_name(model_name)
        eff_preset = provider_preset.strip().lower() if provider_preset else "generic"

        # 通用模型匹配链（provider_preset is None）：exact > longer prefix
        gen_exact = [r for r in self._rows if r.provider_preset is None and r.kind == "exact" and r.match == name]
        gen_prefixes = sorted(
            (
                r
                for r in self._rows
                if r.provider_preset is None and r.kind == "prefix" and r.match and name.startswith(r.match)
            ),
            key=lambda r: len(r.match),
            reverse=True,
        )
        gen_chain = [*gen_exact, *gen_prefixes]

        # 网关×模型特化匹配链（provider_preset == eff_preset）：exact > longer prefix > wildcard
        preset_chain: list[ModelCapability] = []
        if eff_preset:
            p_exact = [
                r for r in self._rows if r.provider_preset == eff_preset and r.kind == "exact" and r.match == name
            ]
            p_prefixes = sorted(
                (
                    r
                    for r in self._rows
                    if r.provider_preset == eff_preset
                    and r.kind == "prefix"
                    and r.match
                    and name.startswith(r.match)
                ),
                key=lambda r: len(r.match),
                reverse=True,
            )
            p_wild = [r for r in self._rows if r.provider_preset == eff_preset and r.kind == "wildcard"]
            preset_chain = [*p_exact, *p_prefixes, *p_wild]

        # 从高到低挑选属性（网关特化优先于通用模型）
        attr_chain = [*preset_chain, *gen_chain]

        def _pick(attr: str, default: Any) -> Any:
            for row in attr_chain:
                val = getattr(row, attr)
                if val is not None:
                    return val
            return default

        # 四层兼容字典叠加（从低到高写入）
        merged_compat: dict[str, Any] = {}
        if api == "openai-responses":
            merged_compat["supports_developer_role"] = True
            merged_compat.setdefault("max_tokens_field", "max_output_tokens")
        elif api == "anthropic-messages":
            merged_compat["mutually_exclusive_temp_top_p"] = True
            merged_compat["supports_temperature_with_thinking"] = False
        if preset_compat:
            merged_compat.update(preset_compat)
        for row in reversed(gen_chain):
            if row.compat:
                merged_compat.update(row.compat)
        for row in reversed(preset_chain):
            if row.compat:
                merged_compat.update(row.compat)
        if model_compat:
            merged_compat.update(model_compat)

        defects: list[str] = []
        transforms: list[str] = []
        for row in attr_chain:
            for d in row.known_defects:
                if d not in defects:
                    defects.append(d)
            for t in row.transform_names:
                if t not in transforms:
                    transforms.append(t)

        # 上下文窗口严格只认精确行，避免不同后缀变体被前缀误放大
        ctx_window = DEFAULT_CONTEXT_WINDOW
        win_source: WindowSource | None = None
        for row in [r for r in attr_chain if r.kind == "exact"]:
            if row.context_window is not None:
                ctx_window = row.context_window
                win_source = row.window_source
                break

        matched_labels: list[str] = []
        if api:
            matched_labels.append(f"api:{api}")
        if eff_preset != "generic":
            matched_labels.append(f"preset:{eff_preset}")
        for row in preset_chain:
            matched_labels.append(f"{eff_preset}:{row.kind}:{row.match}")
        for row in gen_chain:
            matched_labels.append(f"{row.kind}:{row.match}")
        if model_compat:
            matched_labels.append("model:compat_override")

        def _extract_compat_tc(compat_map: Mapping[str, Any] | None) -> ThinkingToggle | None:
            if not compat_map:
                return None
            raw = compat_map.get("thinking_control")
            if raw is None or raw == "" or raw == "auto":
                return None
            if not isinstance(raw, str) or raw not in VALID_THINKING_TOGGLES:
                raise ValueError(f"不支持的 thinking_control 枚举值: {raw!r}")
            return raw  # type: ignore[return-value]

        # 严格四层优先级解析 thinking_toggle：model_compat > preset_chain > gen_chain > preset_compat > default
        eff_thinking: ThinkingToggle = DEFAULT_THINKING_TOGGLE
        tc_l4 = _extract_compat_tc(model_compat)
        if tc_l4 is not None:
            eff_thinking = tc_l4
        else:
            resolved_from_rows: ThinkingToggle | None = None
            for row in (*preset_chain, *gen_chain):
                row_tc = _extract_compat_tc(row.compat) or row.thinking_toggle
                if row_tc is not None:
                    resolved_from_rows = row_tc
                    break
            if resolved_from_rows is not None:
                eff_thinking = resolved_from_rows
            else:
                tc_l1 = _extract_compat_tc(preset_compat)
                if tc_l1 is not None:
                    eff_thinking = tc_l1
        if "thinking_control" in merged_compat:
            merged_compat["thinking_control"] = eff_thinking

        raw_re = merged_compat.get("reasoning_extract")
        eff_reasoning_field: ReasoningField = _pick("reasoning_field", DEFAULT_REASONING_FIELD)
        if raw_re in ("reasoning_content", "reasoning", "both"):
            eff_reasoning_field = raw_re

        raw_rf = merged_compat.get("reasoning_fallback_into_content")
        eff_rf = (
            bool(raw_rf)
            if raw_rf is not None
            else _pick("reasoning_fallback_into_content", DEFAULT_REASONING_FALLBACK)
        )

        # Layer 4 窗口与输出上限覆写（compat 显式声明 > ModelSpec 显式声明 > 能力表精确行 > 保守兜底）
        compat_ctx = merged_compat.get("context_window")
        eff_win_source: WindowSource | None = win_source
        if isinstance(compat_ctx, int) and not isinstance(compat_ctx, bool) and compat_ctx > 0:
            eff_ctx = compat_ctx
            eff_win_source = "explicit"
        elif context_window_override is not None and context_window_override > 0:
            eff_ctx = int(context_window_override)
            eff_win_source = "explicit"
        else:
            eff_ctx = ctx_window

        base_max_out: int | None = _pick("max_output_tokens", None)
        compat_max_out = merged_compat.get("max_output_tokens")
        if isinstance(compat_max_out, int) and not isinstance(compat_max_out, bool) and compat_max_out > 0:
            eff_max_out: int | None = compat_max_out
        elif max_output_tokens_override is not None and max_output_tokens_override > 0:
            eff_max_out = int(max_output_tokens_override)
        else:
            eff_max_out = base_max_out

        return ResolvedCapability(
            thinking_toggle=eff_thinking,
            reasoning_field=eff_reasoning_field,
            reasoning_fallback_into_content=eff_rf,
            input_modalities=_pick("input_modalities", DEFAULT_INPUT_MODALITIES),
            supports_tools=_pick("supports_tools", True),
            supports_prefix_cache=_pick("supports_prefix_cache", False),
            known_defects=tuple(defects),
            matched=tuple(matched_labels),
            context_window=eff_ctx,
            window_source=eff_win_source,
            max_output_tokens=eff_max_out,
            provider_preset=eff_preset,
            compat=merged_compat,
            transform_names=tuple(transforms),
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
        if toggle in ("deepseek_thinking", "zai"):
            return {"thinking": {"type": "enabled" if enabled else "disabled"}}
        if toggle == "qwen_chat_template":
            return {"chat_template_kwargs": {"enable_thinking": bool(enabled)}}
        if toggle == "dashscope":
            return {"enable_thinking": bool(enabled)}
        if toggle == "volcengine":
            return {"thinking": {"type": "enabled" if enabled else "disabled"}}
        if toggle == "minimax":
            return {"reasoning_split": bool(enabled)}
        if toggle == "ollama":
            return {"think": bool(enabled)}
        if toggle == "openrouter":
            return {"reasoning": {"enabled": bool(enabled)}}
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
