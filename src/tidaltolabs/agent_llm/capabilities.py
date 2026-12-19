"""声明式模型能力注册表：唯一模型画像真相源（4 层确定性叠加、窗口上限与思考/兼容契约）。"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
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


_ALLOWED_ROOT_KEYS: frozenset[str] = frozenset({"schema_version", "capabilities"})
_ALLOWED_CAPABILITY_KEYS: frozenset[str] = frozenset(
    {
        "match",
        "kind",
        "context_window",
        "window_source",
        "max_output_tokens",
        "thinking_toggle",
        "reasoning_field",
        "reasoning_fallback_into_content",
        "input_modalities",
        "supports_tools",
        "supports_prefix_cache",
        "known_defects",
        "provider_preset",
        "compat",
        "transform_names",
    }
)
_VALID_WINDOW_SOURCES: frozenset[str] = frozenset({"explicit", "measured", "probed", "typical"})
_VALID_MATCH_KINDS: frozenset[str] = frozenset({"exact", "prefix", "wildcard"})
_VALID_REASONING_FIELDS: frozenset[str] = frozenset({"reasoning_content", "reasoning", "both"})
_VALID_MODALITIES: frozenset[str] = frozenset({"text", "image", "audio", "file"})

#: 模型发布日期 / 快照后缀剥离规则（迭代应用，避免将 `deepseek-v3` 等主版本误剥为家族名）
_VERSION_SUFFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"@\d{8}$"),
    re.compile(r"-v\d+:\d+$"),
    re.compile(r"(?<=-\d{8})-v\d+$"),
    re.compile(r"(?<=-\d{4}-\d{2}-\d{2})-v\d+$"),
    re.compile(r"-\d{4}-\d{2}-\d{2}$"),
    re.compile(r"-\d{8}$"),
    re.compile(r"-\d{2}-\d{2}$"),
    re.compile(r"-(?:preview|exp|experimental|latest|stable|beta|alpha|rc\d*)(?:-[a-z0-9.]+)*$"),
    re.compile(r"-(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])$"),
)


def normalize_model_name(model_name: str | None) -> str:
    """归一化模型名称（剥离常见 `org/model` 厂商前缀、去首尾空白并转小写）。"""
    cleaned = (model_name or "").strip().lower()
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1].strip()
    return cleaned


def strip_model_version_suffix(model_name: str | None) -> str:
    """迭代剥离模型发布日期、预览与 Bedrock 版本后缀，用于窗口与能力精确行二次回退匹配。"""
    current = normalize_model_name(model_name)
    if not current:
        return current
    while True:
        updated = current
        for pattern in _VERSION_SUFFIX_PATTERNS:
            candidate = pattern.sub("", updated)
            if candidate and candidate != updated:
                updated = candidate
                break
        if updated == current:
            break
        current = updated
    return current


def _is_positive_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _validate_capability_entry(entry: Any, idx: int) -> ModelCapability:
    """严格校验单条模型能力 JSON 对象并转化为 ModelCapability。"""
    if not isinstance(entry, Mapping):
        raise ValueError(f"capabilities[{idx}] 必须为对象")
    unknown = sorted(set(entry.keys()) - _ALLOWED_CAPABILITY_KEYS)
    if unknown:
        raise ValueError(f"capabilities[{idx}] 包含未知字段: {unknown}")

    raw_match = entry.get("match")
    if not isinstance(raw_match, str) or not raw_match.strip():
        raise ValueError(f"capabilities[{idx}].match 必须为非空字符串")

    raw_kind = entry.get("kind")
    if not isinstance(raw_kind, str) or raw_kind not in _VALID_MATCH_KINDS:
        raise ValueError(f"capabilities[{idx}].kind 非法: {raw_kind!r}")
    kind: MatchKind = raw_kind  # type: ignore[assignment]

    ctx_win = entry.get("context_window")
    if ctx_win is not None and not _is_positive_int(ctx_win):
        raise ValueError(f"capabilities[{idx}].context_window 必须为正整数（不含 bool）: {ctx_win!r}")

    win_src = entry.get("window_source")
    if win_src is not None and (not isinstance(win_src, str) or win_src not in _VALID_WINDOW_SOURCES):
        raise ValueError(f"capabilities[{idx}].window_source 非法: {win_src!r}")

    max_out = entry.get("max_output_tokens")
    if max_out is not None and not _is_positive_int(max_out):
        raise ValueError(f"capabilities[{idx}].max_output_tokens 必须为正整数（不含 bool）: {max_out!r}")

    thinking_toggle = entry.get("thinking_toggle")
    if thinking_toggle is not None and (
        not isinstance(thinking_toggle, str) or thinking_toggle not in VALID_THINKING_TOGGLES
    ):
        raise ValueError(f"capabilities[{idx}].thinking_toggle 非法: {thinking_toggle!r}")

    reasoning_field = entry.get("reasoning_field")
    if reasoning_field is not None and (
        not isinstance(reasoning_field, str) or reasoning_field not in _VALID_REASONING_FIELDS
    ):
        raise ValueError(f"capabilities[{idx}].reasoning_field 非法: {reasoning_field!r}")

    for bool_key in ("reasoning_fallback_into_content", "supports_tools", "supports_prefix_cache"):
        bval = entry.get(bool_key)
        if bval is not None and not isinstance(bval, bool):
            raise ValueError(f"capabilities[{idx}].{bool_key} 必须为布尔值或 null: {bval!r}")

    raw_mods = entry.get("input_modalities")
    input_modalities: frozenset[Modality] | None = None
    if raw_mods is not None:
        if not isinstance(raw_mods, (list, tuple, set, frozenset)):
            raise ValueError(f"capabilities[{idx}].input_modalities 必须为数组或 null")
        mod_set: set[Modality] = set()
        for mod in raw_mods:
            if not isinstance(mod, str) or mod not in _VALID_MODALITIES:
                raise ValueError(f"capabilities[{idx}].input_modalities 包含非法模态: {mod!r}")
            mod_set.add(mod)  # type: ignore[arg-type]
        input_modalities = frozenset(mod_set)

    raw_defects = entry.get("known_defects", ())
    if not isinstance(raw_defects, (list, tuple)):
        raise ValueError(f"capabilities[{idx}].known_defects 必须为字符串数组")
    known_defects: list[str] = []
    for d in raw_defects:
        if not isinstance(d, str) or not d:
            raise ValueError(f"capabilities[{idx}].known_defects 元素必须为非空字符串")
        known_defects.append(d)

    raw_preset = entry.get("provider_preset")
    if raw_preset is not None and (not isinstance(raw_preset, str) or not raw_preset.strip()):
        raise ValueError(f"capabilities[{idx}].provider_preset 必须为非空字符串或 null")

    raw_compat = entry.get("compat")
    if raw_compat is not None and not isinstance(raw_compat, Mapping):
        raise ValueError(f"capabilities[{idx}].compat 必须为对象或 null")

    raw_transforms = entry.get("transform_names", ())
    if not isinstance(raw_transforms, (list, tuple)):
        raise ValueError(f"capabilities[{idx}].transform_names 必须为字符串数组")
    transform_names: list[str] = []
    for t in raw_transforms:
        if not isinstance(t, str) or not t:
            raise ValueError(f"capabilities[{idx}].transform_names 元素必须为非空字符串")
        transform_names.append(t)

    return _normalize_row(
        ModelCapability(
            match=raw_match,
            kind=kind,
            context_window=ctx_win,
            window_source=win_src,  # type: ignore[arg-type]
            max_output_tokens=max_out,
            thinking_toggle=thinking_toggle,  # type: ignore[arg-type]
            reasoning_field=reasoning_field,  # type: ignore[arg-type]
            reasoning_fallback_into_content=entry.get("reasoning_fallback_into_content"),
            input_modalities=input_modalities,
            supports_tools=entry.get("supports_tools"),
            supports_prefix_cache=entry.get("supports_prefix_cache"),
            known_defects=tuple(known_defects),
            provider_preset=raw_preset,
            compat=dict(raw_compat) if raw_compat is not None else None,
            transform_names=tuple(transform_names),
        )
    )


def load_capabilities_from_json(
    raw: Mapping[str, Any] | str | bytes,
    *,
    reject_duplicates: bool = True,
) -> tuple[ModelCapability, ...]:
    """解析并严格校验模型能力 JSON（拒绝未知键、非法枚举/数值及重复唯一键）。"""
    if isinstance(raw, (str, bytes)):
        try:
            parsed: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"模型能力 JSON 解析失败: {exc}") from exc
    else:
        parsed = raw

    if not isinstance(parsed, Mapping):
        raise ValueError("模型能力 JSON 根节点必须为对象")
    unknown_root = sorted(set(parsed.keys()) - _ALLOWED_ROOT_KEYS)
    if unknown_root:
        raise ValueError(f"模型能力 JSON 根节点包含未知字段: {unknown_root}")

    version = parsed.get("schema_version")
    if isinstance(version, bool) or version != 1:
        raise ValueError(f"不支持的模型能力 schema_version: {version!r}，当前仅支持 1")

    raw_items = parsed.get("capabilities")
    if not isinstance(raw_items, list):
        raise ValueError("模型能力 JSON 的 capabilities 字段必须为数组")

    seen_keys: set[tuple[str | None, MatchKind, str]] = set()
    rows: list[ModelCapability] = []
    for idx, entry in enumerate(raw_items):
        row = _validate_capability_entry(entry, idx)
        key = (row.provider_preset, row.kind, row.match)
        if reject_duplicates and key in seen_keys:
            raise ValueError(f"模型能力 JSON 包含重复键: {key!r}")
        seen_keys.add(key)
        rows.append(row)
    return tuple(rows)


def load_capabilities_file(path: str | Path, *, reject_duplicates: bool = True) -> tuple[ModelCapability, ...]:
    """从指定路径读取并严格校验模型能力 JSON 文件。"""
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    return load_capabilities_from_json(text, reject_duplicates=reject_duplicates)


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


def _load_builtin_capabilities() -> tuple[ModelCapability, ...]:
    raw_text = (
        files("tidaltolabs.agent_llm").joinpath("data").joinpath("capabilities.json").read_text(encoding="utf-8")
    )
    return load_capabilities_from_json(raw_text, reject_duplicates=True)


#: 内置公开模型家族、主流型号及网关组合特化能力表（自 `data/capabilities.json` 加载；严守 C21）。
DEFAULT_MODEL_CAPABILITIES: tuple[ModelCapability, ...] = _load_builtin_capabilities()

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

    def with_override_file(self, path: str | Path) -> ModelCapabilityRegistry:
        """基于当前注册表加载外部 JSON 覆写文件并派生新实例（不修改原实例）。"""
        return self.with_overrides(load_capabilities_file(path, reject_duplicates=True))

    @classmethod
    def from_file(cls, path: str | Path) -> ModelCapabilityRegistry:
        """从外部 JSON 文件构建独立的模型能力注册表。"""
        return cls(load_capabilities_file(path, reject_duplicates=True))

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
        base_name = strip_model_version_suffix(name)
        eff_preset = provider_preset.strip().lower() if provider_preset else "generic"

        # 通用模型匹配链（provider_preset is None）：exact_raw > exact_base > longer prefix
        gen_exact_raw = [r for r in self._rows if r.provider_preset is None and r.kind == "exact" and r.match == name]
        gen_exact_base = (
            [r for r in self._rows if r.provider_preset is None and r.kind == "exact" and r.match == base_name]
            if base_name != name
            else []
        )
        gen_prefixes = sorted(
            (
                r
                for r in self._rows
                if r.provider_preset is None and r.kind == "prefix" and r.match and name.startswith(r.match)
            ),
            key=lambda r: len(r.match),
            reverse=True,
        )
        gen_chain = [*gen_exact_raw, *gen_exact_base, *gen_prefixes]

        # 网关×模型特化匹配链（provider_preset == eff_preset）：exact_raw > exact_base > longer prefix > wildcard
        preset_chain: list[ModelCapability] = []
        if eff_preset:
            p_exact_raw = [
                r for r in self._rows if r.provider_preset == eff_preset and r.kind == "exact" and r.match == name
            ]
            p_exact_base = (
                [
                    r
                    for r in self._rows
                    if r.provider_preset == eff_preset and r.kind == "exact" and r.match == base_name
                ]
                if base_name != name
                else []
            )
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
            preset_chain = [*p_exact_raw, *p_exact_base, *p_prefixes, *p_wild]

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
        """判断指定模型（含剥离日期/预览后缀后的基名）是否已登记精确上下文窗口。"""
        name = normalize_model_name(model_name)
        base_name = strip_model_version_suffix(name)
        candidates = {name, base_name}
        return any(
            r.kind == "exact" and r.context_window is not None and r.match in candidates
            for r in self._rows
        )

    def thinking_extra_body(
        self,
        model_name: str | None,
        enabled: bool,
        *,
        provider_preset: str | None = None,
        preset_compat: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """将思考开关语义翻译为 OpenAI 兼容网关的私有请求体字段；未知家族返回空字典不瞎猜。"""
        toggle = self.resolve(
            model_name,
            provider_preset=provider_preset,
            preset_compat=preset_compat,
        ).thinking_toggle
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


def thinking_extra_body(
    model_name: str | None,
    enabled: bool,
    *,
    provider_preset: str | None = None,
    preset_compat: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """使用全局默认注册表生成思考开关私有参数。"""
    return DEFAULT_CAPABILITY_REGISTRY.thinking_extra_body(
        model_name,
        enabled,
        provider_preset=provider_preset,
        preset_compat=preset_compat,
    )
