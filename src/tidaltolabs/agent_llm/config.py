"""配置加载、${env:VAR} 环境变量解析与双模热配置源抽象。

规范配置写法约定（1.0 冻结基准）：
- `providers` / `models` 推荐使用键值映射 `{id: {...}}`（同时兼容列表 `[{id: ...}]`）；
- 鉴权凭据统一放在 `auth.token`（顶层 `api_key` 为便捷简写），`api_version` 推荐置于 `extra_options.api_version`。
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

import yaml

from tidaltolabs.agent_llm.errors import ProviderConfigError
from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY, ProviderPresetRegistry
from tidaltolabs.agent_llm.types import (
    AuthConfig,
    LlmKitConfig,
    ModelKind,
    ModelSpec,
    ProviderConfig,
    SlotBinding,
)

logger = logging.getLogger(__name__)

_ENV_PATTERN = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def resolve_env_placeholders(value: str, *, environ: Mapping[str, str] | None = None) -> str:
    """解析字符串中的 `${env:VAR}` 与 `${env:VAR:-default}` 占位符。"""
    env = os.environ if environ is None else environ

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default = match.group(2)
        if var_name in env:
            return env[var_name]
        if default is not None:
            return default
        raise ProviderConfigError(f"缺少环境变量 {var_name}，无法解析配置占位符")

    return _ENV_PATTERN.sub(_replace, value)


def _resolve_recursive(node: Any, *, environ: Mapping[str, str] | None = None) -> Any:
    if isinstance(node, str):
        return resolve_env_placeholders(node, environ=environ)
    if isinstance(node, list):
        return [_resolve_recursive(item, environ=environ) for item in node]
    if isinstance(node, Mapping):
        return {k: _resolve_recursive(v, environ=environ) for k, v in node.items()}
    return node


def _normalize_named_entries(raw_section: Any, *, section_name: str) -> list[dict[str, Any]]:
    """同时兼容列表形式 `[{id: ...}]` 与字典形式 `{id: {...}}` 配置写法。"""
    if not raw_section:
        return []
    if isinstance(raw_section, Mapping):
        items: list[dict[str, Any]] = []
        for entry_id, entry_body in raw_section.items():
            if not isinstance(entry_body, Mapping):
                raise ProviderConfigError(f"{section_name}.{entry_id} 必须为映射对象")
            merged = dict(entry_body)
            merged.setdefault("id", str(entry_id))
            items.append(merged)
        return items
    if isinstance(raw_section, list):
        return [dict(item) if isinstance(item, Mapping) else item for item in raw_section]
    raise ProviderConfigError(f"{section_name} 必须为列表或键值映射")


def _parse_positive_int(raw: Any, label: str) -> int:
    """严格解析正整数（拒绝 bool、浮点截断及非 ASCII 数字串）。"""
    if isinstance(raw, bool):
        raise ProviderConfigError(f"{label} 必须为正整数: {raw!r}")
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, str) and raw.strip().isascii() and raw.strip().isdigit():
        val = int(raw.strip())
    else:
        raise ProviderConfigError(f"{label} 必须为正整数: {raw!r}")
    if val <= 0:
        raise ProviderConfigError(f"{label} 必须大于 0: {raw!r}")
    return val


def _parse_non_negative_float(raw: Any, label: str) -> float:
    """严格解析非负有限浮点数（拒绝 bool、NaN、inf 与负数）。"""
    if isinstance(raw, bool):
        raise ProviderConfigError(f"{label} 必须为非负有限数字: {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ProviderConfigError(f"{label} 必须为非负有限数字: {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ProviderConfigError(f"{label} 必须为非负有限数字: {raw!r}")
    return val


def parse_config_dict(
    raw: Mapping[str, Any],
    *,
    environ: Mapping[str, str] | None = None,
    preset_registry: ProviderPresetRegistry | None = None,
) -> LlmKitConfig:
    """将 YAML/JSON 字典解析为强类型 LlmKitConfig，并展开环境变量占位符。"""
    resolved = _resolve_recursive(raw, environ=environ)
    if not isinstance(resolved, Mapping):
        raise ProviderConfigError("配置根节点必须为对象")
    eff_presets = preset_registry or DEFAULT_PRESET_REGISTRY

    providers: dict[str, ProviderConfig] = {}
    for p_item in _normalize_named_entries(resolved.get("providers"), section_name="providers"):
        if not isinstance(p_item, Mapping) or not p_item.get("id"):
            raise ProviderConfigError("provider 配置必须包含 id")
        raw_preset_id = p_item.get("preset")
        preset_obj: Any = None
        if raw_preset_id is not None and str(raw_preset_id).strip():
            preset_obj = eff_presets.get(str(raw_preset_id))
            if preset_obj is None:
                raise ProviderConfigError(f"provider {p_item['id']} 引用了未知 preset: {raw_preset_id!r}")
        raw_base_url = p_item.get("base_url") or (preset_obj.default_base_url if preset_obj else "")
        if not raw_base_url:
            raise ProviderConfigError("provider 配置必须包含 id 与 base_url（或包含默认地址的有效 preset）")
        auth_raw = p_item.get("auth") or {}
        if not isinstance(auth_raw, Mapping):
            raise ProviderConfigError(f"provider {p_item['id']} 的 auth 必须为字典映射")
        default_auth_type = preset_obj.default_auth_type if preset_obj else "bearer"
        raw_auth_type = auth_raw.get("type", default_auth_type)
        if raw_auth_type not in ("none", "bearer", "header", "query"):
            raise ProviderConfigError(f"provider {p_item['id']} 使用了不支持的 auth.type: {raw_auth_type!r}")
        default_header_name = preset_obj.default_auth_header if preset_obj else "Authorization"
        default_query_param = preset_obj.default_query_param if preset_obj else "key"
        auth_token = "" if raw_auth_type == "none" else str(auth_raw.get("token") or p_item.get("api_key") or "")
        auth = AuthConfig(
            type=raw_auth_type,
            token=auth_token,
            header_name=str(auth_raw.get("header_name") or default_header_name),
            query_param=str(auth_raw.get("query_param") or default_query_param),
        )
        headers: dict[str, str] = dict(preset_obj.default_headers) if preset_obj else {}
        headers.update({str(k): str(v) for k, v in (p_item.get("default_headers") or {}).items()})
        extra_opts = dict(p_item.get("extra_options") or {})
        if p_item.get("api_version"):
            extra_opts.setdefault("api_version", str(p_item["api_version"]))
        elif preset_obj and preset_obj.api_version_default:
            extra_opts.setdefault("api_version", preset_obj.api_version_default)
        pid = str(p_item["id"])
        raw_timeout = p_item.get("timeout_ms", 60_000)
        timeout_ms = _parse_positive_int(raw_timeout, f"provider {pid} 的 timeout_ms")
        providers[pid] = ProviderConfig(
            id=pid,
            base_url=str(raw_base_url).rstrip("/"),
            auth=auth,
            timeout_ms=timeout_ms,
            default_headers=headers,
            proxy_url=p_item.get("proxy_url"),
            preset=str(raw_preset_id).strip().lower() if raw_preset_id else None,
            extra_options=extra_opts,
        )

    models: dict[str, ModelSpec] = {}
    for m_item in _normalize_named_entries(resolved.get("models"), section_name="models"):
        if not isinstance(m_item, Mapping) or not m_item.get("id") or not m_item.get("provider"):
            raise ProviderConfigError("model 配置必须包含 id 与 provider")
        mid = str(m_item["id"])
        provider_id = str(m_item["provider"])
        if provider_id not in providers:
            raise ProviderConfigError(f"模型 {mid} 引用了未定义 provider: {provider_id}")
        raw_kind = m_item.get("kind")
        if not raw_kind or raw_kind not in ("chat", "decision", "embedding", "rerank"):
            raise ProviderConfigError(f"模型 {mid} 缺少或声明了不支持的模型类别: {raw_kind!r}")
        kind: ModelKind = raw_kind
        raw_compat = dict(m_item.get("compat") or {})
        raw_ctx = m_item.get("context_window")
        raw_max_out = m_item.get("max_output_tokens")
        parsed_ctx: int | None = (
            _parse_positive_int(raw_ctx, f"模型 {mid} 的 context_window") if raw_ctx is not None else None
        )
        parsed_max_out: int | None = (
            _parse_positive_int(raw_max_out, f"模型 {mid} 的 max_output_tokens") if raw_max_out is not None else None
        )
        cost_in = _parse_non_negative_float(
            m_item.get("cost_per_million_input", 0.0),
            f"模型 {mid} 的 cost_per_million_input",
        )
        cost_out = _parse_non_negative_float(
            m_item.get("cost_per_million_output", 0.0),
            f"模型 {mid} 的 cost_per_million_output",
        )
        provider_obj = providers[provider_id]
        preset_for_model = eff_presets.get(provider_obj.preset) if provider_obj.preset else None
        raw_api = m_item.get("api") or (preset_for_model.default_api if preset_for_model and kind == "chat" else "")
        if not raw_api:
            raise ProviderConfigError(f"模型 {mid} 必须声明 api 协议")
        models[mid] = ModelSpec(
            id=mid,
            provider=provider_id,
            model_name=str(m_item.get("model_name") or mid.split("/", 1)[-1]),
            kind=kind,
            api=str(raw_api),
            context_window=parsed_ctx,
            max_output_tokens=parsed_max_out,
            compat=raw_compat,
            cost_per_million_input=cost_in,
            cost_per_million_output=cost_out,
        )

    slots: dict[str, SlotBinding] = {}
    slots_raw = resolved.get("slots") or {}
    if not isinstance(slots_raw, Mapping):
        raise ProviderConfigError("slots 必须为键值映射")
    for slot_name, s_item in slots_raw.items():
        if not isinstance(s_item, Mapping) or not s_item.get("primary") or not s_item.get("kind"):
            raise ProviderConfigError(f"槽位 {slot_name} 必须包含 kind 与 primary")
        s_kind = s_item["kind"]
        if s_kind not in ("chat", "decision", "embedding", "rerank"):
            raise ProviderConfigError(f"槽位 {slot_name} 声明了不支持的类别: {s_kind!r}")
        primary_id = str(s_item["primary"])
        if primary_id not in models:
            raise ProviderConfigError(f"槽位 {slot_name} 的 primary 引用了未定义模型: {primary_id}")
        if models[primary_id].kind != s_kind:
            raise ProviderConfigError(
                f"槽位 {slot_name}（kind={s_kind}）的 primary 模型 {primary_id} 类别不匹配: {models[primary_id].kind}"
            )
        fallbacks = tuple(str(fb) for fb in (s_item.get("fallbacks") or ()))
        for fb_id in fallbacks:
            if fb_id not in models:
                raise ProviderConfigError(f"槽位 {slot_name} 的 fallback 引用了未定义模型: {fb_id}")
            if models[fb_id].kind != s_kind:
                raise ProviderConfigError(
                    f"槽位 {slot_name}（kind={s_kind}）的 fallback 模型 {fb_id} 类别不匹配: {models[fb_id].kind}"
                )
        slots[str(slot_name)] = SlotBinding(
            slot=str(slot_name),
            kind=s_kind,
            primary=primary_id,
            fallbacks=fallbacks,
            fail_open=bool(s_item.get("fail_open", False)),
        )

    return LlmKitConfig(providers=providers, models=models, slots=slots)


def load_config_file(
    path: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
    preset_registry: ProviderPresetRegistry | None = None,
) -> LlmKitConfig:
    """从 YAML 或 JSON 文件读取并解析配置。"""
    target = Path(path)
    if not target.exists():
        raise ProviderConfigError(f"配置文件不存在: {target}")
    raw_text = target.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text) if target.suffix.lower() == ".json" else yaml.safe_load(raw_text)
    except (json.JSONDecodeError, yaml.YAMLError, ValueError) as exc:
        raise ProviderConfigError(f"配置文件语法解析失败 ({target}): {exc}") from exc
    if not isinstance(data, Mapping):
        raise ProviderConfigError(f"配置文件格式无效: {target}")
    return parse_config_dict(data, environ=environ, preset_registry=preset_registry)


class ConfigSource(Protocol):
    """配置源抽象协议，支持静态、本地文件热监听与远程配置中心注入。"""

    async def load(self) -> LlmKitConfig: ...

    def watch(self, on_change: Callable[[LlmKitConfig], Awaitable[None]]) -> Callable[[], None]: ...


class StaticConfigSource:
    """内存静态配置源（常用于测试或代码装配）。"""

    def __init__(self, config: LlmKitConfig) -> None:
        self._config = config

    async def load(self) -> LlmKitConfig:
        return self._config

    def watch(self, on_change: Callable[[LlmKitConfig], Awaitable[None]]) -> Callable[[], None]:
        return lambda: None


class FileConfigSource:
    """本地 JSON/YAML 文件配置源，支持基于 mtime 的异步轮询热更新。"""

    def __init__(
        self,
        path: str | Path,
        *,
        poll_interval_sec: float = 2.0,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self._path = Path(path)
        self._poll_interval_sec = max(0.2, poll_interval_sec)
        self._environ = environ

    async def load(self) -> LlmKitConfig:
        return await asyncio.to_thread(load_config_file, self._path, environ=self._environ)

    def watch(self, on_change: Callable[[LlmKitConfig], Awaitable[None]]) -> Callable[[], None]:
        stop_event = asyncio.Event()
        try:
            last_mtime = self._path.stat().st_mtime_ns
        except OSError:
            last_mtime = 0

        async def _read_mtime() -> int | None:
            def _stat() -> int | None:
                try:
                    return self._path.stat().st_mtime_ns
                except OSError:
                    return None

            return await asyncio.to_thread(_stat)

        async def _loop() -> None:
            nonlocal last_mtime
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=self._poll_interval_sec)
                    break
                except asyncio.TimeoutError:
                    pass
                cur_mtime = await _read_mtime()
                if cur_mtime is None:
                    continue
                if cur_mtime != last_mtime:
                    try:
                        cfg = await asyncio.to_thread(load_config_file, self._path, environ=self._environ)
                        await on_change(cfg)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        # 仅在加载与回调均成功后更新 last_mtime，失败时保留上一版并允许后续周期重试
                        logger.warning("[agent-llm] 热重载配置文件 %s 失败，保留上一版配置: %s", self._path, exc)
                    else:
                        last_mtime = cur_mtime

        task = asyncio.create_task(_loop())
        active_tasks: set[asyncio.Task[None]] = {task}

        def _on_done(done_task: asyncio.Task[None]) -> None:
            active_tasks.discard(done_task)
            if done_task.cancelled():
                return
            exc = done_task.exception()
            if exc is not None:
                logger.warning("[agent-llm] 配置文件监听任务异常退出 (%s): %s", self._path, exc)

        task.add_done_callback(_on_done)

        def _cancel() -> None:
            stop_event.set()
            if not task.done():
                task.cancel()

        return _cancel


class CallbackConfigSource:
    """自定义异步拉取回调配置源（适配数据库 / Nacos / 远程配置中心）。"""

    def __init__(self, loader: Callable[[], Awaitable[LlmKitConfig]]) -> None:
        self._loader = loader

    async def load(self) -> LlmKitConfig:
        return await self._loader()

    def watch(self, on_change: Callable[[LlmKitConfig], Awaitable[None]]) -> Callable[[], None]:
        return lambda: None
