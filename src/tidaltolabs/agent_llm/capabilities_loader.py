"""模型能力表 JSON Schema 严格校验与加载器（从 capabilities.py 拆分）。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tidaltolabs.agent_llm.capabilities import MatchKind, Modality, ModelCapability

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


def _is_positive_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _validate_capability_entry(entry: Any, idx: int) -> ModelCapability:
    """严格校验单条模型能力 JSON 对象并转化为 ModelCapability。"""
    from tidaltolabs.agent_llm.capabilities import ModelCapability, _normalize_row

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


def load_builtin_capabilities() -> tuple[ModelCapability, ...]:
    """从包内置 `data/capabilities.json` 加载并校验默认能力表。"""
    raw_text = (
        files("tidaltolabs.agent_llm").joinpath("data").joinpath("capabilities.json").read_text(encoding="utf-8")
    )
    return load_capabilities_from_json(raw_text, reject_duplicates=True)
