"""主流国际与国内模型网关预设注册表（零重依赖、支持 JSON 数据目录、外部覆写与按 base_url 自动识别）。"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

from tidaltolabs.agent_llm.errors import ProviderConfigError
from tidaltolabs.agent_llm.types import AuthConfig, AuthType, ProviderConfig

_VALID_AUTH_TYPES: frozenset[str] = frozenset({"none", "bearer", "header", "query"})
_ALLOWED_ROOT_KEYS: frozenset[str] = frozenset({"schema_version", "presets"})
_ALLOWED_PRESET_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "display_name",
        "default_api",
        "default_base_url",
        "default_auth_type",
        "default_auth_header",
        "default_query_param",
        "default_headers",
        "url_patterns",
        "default_compat",
        "models_endpoint_path",
        "api_version_default",
    }
)


@dataclass(frozen=True, kw_only=True)
class ProviderPreset:
    """不可变的供应商网关接入预设。"""

    id: str
    display_name: str
    default_api: str = "openai-completions"
    default_base_url: str = ""
    default_auth_type: AuthType = "bearer"
    default_auth_header: str = "Authorization"
    default_query_param: str = "key"
    default_headers: Mapping[str, str] = field(default_factory=dict)
    url_patterns: tuple[str, ...] = ()
    default_compat: Mapping[str, Any] = field(default_factory=dict)
    models_endpoint_path: str | None = None
    api_version_default: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "default_headers", dict(self.default_headers))
        object.__setattr__(self, "default_compat", dict(self.default_compat))
        object.__setattr__(self, "url_patterns", tuple(self.url_patterns))

    def matches_url(self, base_url: str) -> bool:
        """判断给定 base_url 是否命中当前预设特征。"""
        lowered = (base_url or "").strip().lower()
        if not lowered or not self.url_patterns:
            return False
        return any(re.search(pat, lowered) is not None for pat in self.url_patterns)

    def build_provider(
        self,
        *,
        api_key: str = "",
        id: str | None = None,
        base_url: str | None = None,
        timeout_ms: int = 60_000,
        default_headers: Mapping[str, str] | None = None,
        proxy_url: str | None = None,
        api_version: str | None = None,
    ) -> ProviderConfig:
        """基于当前预设快速构造强类型 ProviderConfig。"""
        eff_base = (base_url or self.default_base_url).rstrip("/")
        if not eff_base:
            raise ProviderConfigError(f"预设 {self.id} 未包含默认地址，请显式传入 base_url")
        headers = {str(k): str(v) for k, v in self.default_headers.items()}
        if default_headers:
            headers.update({str(k): str(v) for k, v in default_headers.items()})
        auth_type: AuthType = self.default_auth_type
        if not api_key and auth_type != "none":
            auth_type = "none" if self.id in {"ollama", "vllm", "sglang"} else auth_type
        auth = AuthConfig(
            type=auth_type,
            token=api_key,
            header_name=self.default_auth_header,
            query_param=self.default_query_param,
        )
        eff_api_ver = api_version if api_version is not None else self.api_version_default
        extra_options: dict[str, Any] = {}
        if eff_api_ver:
            extra_options["api_version"] = eff_api_ver
        return ProviderConfig(
            id=id or self.id,
            base_url=eff_base,
            auth=auth,
            timeout_ms=timeout_ms,
            default_headers=headers,
            proxy_url=proxy_url,
            preset=self.id,
            extra_options=extra_options,
        )


def _validate_preset_entry(entry: Any, idx: int) -> ProviderPreset:
    """严格校验单条预设 JSON 对象并转化为 ProviderPreset。"""
    if not isinstance(entry, Mapping):
        raise ValueError(f"presets[{idx}] 必须为对象")
    unknown = sorted(set(entry.keys()) - _ALLOWED_PRESET_KEYS)
    if unknown:
        raise ValueError(f"presets[{idx}] 包含未知字段: {unknown}")

    raw_id = entry.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError(f"presets[{idx}].id 必须为非空字符串")
    preset_id = raw_id.strip().lower()

    raw_name = entry.get("display_name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError(f"presets[{idx}].display_name 必须为非空字符串")
    display_name = raw_name.strip()

    default_api = entry.get("default_api", "openai-completions")
    if not isinstance(default_api, str) or not default_api.strip():
        raise ValueError(f"presets[{idx}].default_api 必须为非空字符串")

    default_base_url = entry.get("default_base_url", "")
    if not isinstance(default_base_url, str):
        raise ValueError(f"presets[{idx}].default_base_url 必须为字符串")

    raw_auth_type = entry.get("default_auth_type", "bearer")
    if not isinstance(raw_auth_type, str) or raw_auth_type not in _VALID_AUTH_TYPES:
        raise ValueError(f"presets[{idx}].default_auth_type 非法: {raw_auth_type!r}")
    default_auth_type: AuthType = raw_auth_type  # type: ignore[assignment]

    default_auth_header = entry.get("default_auth_header", "Authorization")
    if not isinstance(default_auth_header, str):
        raise ValueError(f"presets[{idx}].default_auth_header 必须为字符串")

    default_query_param = entry.get("default_query_param", "key")
    if not isinstance(default_query_param, str):
        raise ValueError(f"presets[{idx}].default_query_param 必须为字符串")

    raw_headers = entry.get("default_headers", {})
    if not isinstance(raw_headers, Mapping):
        raise ValueError(f"presets[{idx}].default_headers 必须为对象")
    headers: dict[str, str] = {}
    for hk, hv in raw_headers.items():
        if not isinstance(hk, str) or not isinstance(hv, str):
            raise ValueError(f"presets[{idx}].default_headers 键值必须均为字符串")
        headers[hk] = hv

    raw_patterns = entry.get("url_patterns", ())
    if not isinstance(raw_patterns, (list, tuple)):
        raise ValueError(f"presets[{idx}].url_patterns 必须为字符串数组")
    patterns: list[str] = []
    for p_idx, pat in enumerate(raw_patterns):
        if not isinstance(pat, str) or not pat:
            raise ValueError(f"presets[{idx}].url_patterns[{p_idx}] 必须为非空字符串")
        try:
            re.compile(pat)
        except re.error as exc:
            raise ValueError(f"presets[{idx}].url_patterns[{p_idx}] 正则无效 ({pat!r}): {exc}") from exc
        patterns.append(pat)

    raw_compat = entry.get("default_compat", {})
    if not isinstance(raw_compat, Mapping):
        raise ValueError(f"presets[{idx}].default_compat 必须为对象")

    models_endpoint_path = entry.get("models_endpoint_path")
    if models_endpoint_path is not None and not isinstance(models_endpoint_path, str):
        raise ValueError(f"presets[{idx}].models_endpoint_path 必须为字符串或 null")

    api_version_default = entry.get("api_version_default")
    if api_version_default is not None and not isinstance(api_version_default, str):
        raise ValueError(f"presets[{idx}].api_version_default 必须为字符串或 null")

    return ProviderPreset(
        id=preset_id,
        display_name=display_name,
        default_api=default_api,
        default_base_url=default_base_url,
        default_auth_type=default_auth_type,
        default_auth_header=default_auth_header,
        default_query_param=default_query_param,
        default_headers=headers,
        url_patterns=tuple(patterns),
        default_compat=dict(raw_compat),
        models_endpoint_path=models_endpoint_path,
        api_version_default=api_version_default,
    )


def load_presets_from_json(
    raw: Mapping[str, Any] | str | bytes,
    *,
    require_generic: bool = False,
) -> tuple[ProviderPreset, ...]:
    """解析并严格校验网关预设 JSON（拒绝未知键、无效正则与重复 id）。"""
    if isinstance(raw, (str, bytes)):
        try:
            parsed: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"预设 JSON 解析失败: {exc}") from exc
    else:
        parsed = raw

    if not isinstance(parsed, Mapping):
        raise ValueError("预设 JSON 根节点必须为对象")
    unknown_root = sorted(set(parsed.keys()) - _ALLOWED_ROOT_KEYS)
    if unknown_root:
        raise ValueError(f"预设 JSON 根节点包含未知字段: {unknown_root}")

    version = parsed.get("schema_version")
    if isinstance(version, bool) or version != 1:
        raise ValueError(f"不支持的预设 schema_version: {version!r}，当前仅支持 1")

    raw_items = parsed.get("presets")
    if not isinstance(raw_items, list):
        raise ValueError("预设 JSON 的 presets 字段必须为数组")

    seen_ids: set[str] = set()
    presets: list[ProviderPreset] = []
    for idx, entry in enumerate(raw_items):
        preset = _validate_preset_entry(entry, idx)
        if preset.id in seen_ids:
            raise ValueError(f"预设 JSON 包含重复 id: {preset.id!r}")
        seen_ids.add(preset.id)
        presets.append(preset)

    if require_generic and "generic" not in seen_ids:
        raise ValueError("内置预设 JSON 必须包含 'generic' 兜底预设")
    return tuple(presets)


def load_presets_file(path: str | Path, *, require_generic: bool = False) -> tuple[ProviderPreset, ...]:
    """从指定路径读取并严格校验网关预设 JSON 文件。"""
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    return load_presets_from_json(text, require_generic=require_generic)


def _load_builtin_presets() -> tuple[ProviderPreset, ...]:
    raw_text = (
        files("tidaltolabs.agent_llm").joinpath("data").joinpath("presets.json").read_text(encoding="utf-8")
    )
    return load_presets_from_json(raw_text, require_generic=True)


#: 内置国内外主流网关预设表（自 `data/presets.json` 加载，吸收 zcode / pi-ai / LiteLLM 公开标准端点特征）。
DEFAULT_PROVIDER_PRESETS: tuple[ProviderPreset, ...] = _load_builtin_presets()


class ProviderPresetRegistry:
    """可扩展的网关预设注册表：显式 preset > base_url 特征 > generic 纯协议兜底。"""

    def __init__(self, presets: Sequence[ProviderPreset] = DEFAULT_PROVIDER_PRESETS) -> None:
        self._presets: dict[str, ProviderPreset] = {p.id.strip().lower(): p for p in presets}

    def register(self, preset: ProviderPreset) -> None:
        """注册或覆盖网关预设。"""
        self._presets[preset.id.strip().lower()] = preset

    def with_overrides(self, presets: Sequence[ProviderPreset]) -> ProviderPresetRegistry:
        """基于当前注册表派生带覆盖项的新实例（不修改原实例）。"""
        clone = ProviderPresetRegistry(tuple(self._presets.values()))
        for preset in presets:
            clone.register(preset)
        return clone

    def with_override_file(self, path: str | Path) -> ProviderPresetRegistry:
        """基于当前注册表加载外部 JSON 覆写文件并派生新实例（不修改原实例）。"""
        return self.with_overrides(load_presets_file(path, require_generic=False))

    @classmethod
    def from_file(cls, path: str | Path, *, require_generic: bool = False) -> ProviderPresetRegistry:
        """从外部 JSON 文件构建独立的网关预设注册表。"""
        return cls(load_presets_file(path, require_generic=require_generic))

    def get(self, preset_id: str) -> ProviderPreset | None:
        """按预设 ID 查询；不存在返回 None。"""
        return self._presets.get(preset_id.strip().lower())

    def list_presets(self) -> tuple[ProviderPreset, ...]:
        """列出当前全部已注册预设。"""
        return tuple(self._presets.values())

    def detect(self, provider: ProviderConfig) -> ProviderPreset:
        """按显式 preset > base_url 正则 > generic 兜底解析供应商预设。"""
        fallback = self._presets.get("generic")
        if provider.preset:
            explicit = self.get(provider.preset)
            if explicit is not None:
                return explicit
            if fallback is not None:
                return fallback
            raise ProviderConfigError("预设注册表缺少 'generic' 兜底预设")

        for preset in self._presets.values():
            if preset.id == "generic":
                continue
            if preset.matches_url(provider.base_url):
                return preset

        if fallback is not None:
            return fallback
        raise ProviderConfigError("预设注册表缺少 'generic' 兜底预设")


#: Azure OpenAI 默认 API 版本回退值
DEFAULT_AZURE_API_VERSION = "2024-10-21"


def resolve_azure_api_version(
    provider: ProviderConfig,
    preset: ProviderPreset | None = None,
) -> str:
    """解析 Azure OpenAI 请求的 api-version 参数（provider 覆盖 > preset 默认 > 全局默认）。"""
    explicit = provider.extra_options.get("api_version")
    preset_default = preset.api_version_default if preset is not None else None
    return str(explicit or preset_default or DEFAULT_AZURE_API_VERSION)


#: 全局默认网关预设注册表
DEFAULT_PRESET_REGISTRY = ProviderPresetRegistry()
