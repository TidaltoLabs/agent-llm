"""Wire API 适配器基类、HTTP 客户端构建辅助及可扩展协议注册表。"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from tidaltolabs.agent_llm.assembly import AssembledRequest, RegistryBundle, RequestTransformRegistry
    from tidaltolabs.agent_llm.capabilities import ModelCapabilityRegistry
    from tidaltolabs.agent_llm.handoff import HandoffPolicy
    from tidaltolabs.agent_llm.presets import ProviderPreset, ProviderPresetRegistry

import time

import httpx

from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.types import (
    ChatOptions,
    ChatResponse,
    ChatStreamChunk,
    DecisionQuestion,
    DecisionResult,
    EmbeddingResult,
    LlmMessage,
    ModelSpec,
    PingResult,
    ProviderConfig,
    RerankResult,
)


def build_request_headers(provider: ProviderConfig, *, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """合并供应商默认头、认证头与调用级附加头。"""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    headers.update(provider.default_headers)
    headers.update(provider.auth.build_headers())
    if extra:
        headers.update(extra)
    return headers


def _parse_retry_after(response: httpx.Response) -> float | None:
    """解析上游 Retry-After 响应头（同时支持非负秒数与 RFC 7231 HTTP-date）。"""
    raw = response.headers.get("Retry-After") or response.headers.get("retry-after")
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        try:
            dt = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta) if math.isfinite(delta) else None
    if math.isfinite(val) and val >= 0:
        return val
    return None


def _build_http_error(response: httpx.Response, provider_id: str, api_name: str, snippet: str) -> LlmError:
    status = response.status_code
    retryable = status in (408, 429, 500, 502, 503, 504)
    return LlmError(
        f"UPSTREAM_HTTP_{status}",
        f"供应商 {provider_id}（{api_name}）返回 HTTP {status}: {snippet}",
        status_code=status,
        retryable=retryable,
        retry_after=_parse_retry_after(response),
    )


def raise_for_http_error(response: httpx.Response, provider_id: str, api_name: str) -> None:
    """将上游非 2xx HTTP 状态码映射为结构化 LlmError（不含敏感头）。"""
    if 200 <= response.status_code < 300:
        return
    snippet = ""
    try:
        snippet = response.text[:240]
    except Exception:
        snippet = ""
    raise _build_http_error(response, provider_id, api_name, snippet)


async def raise_for_http_error_async(response: httpx.Response, provider_id: str, api_name: str) -> None:
    """异步安全版 HTTP 错误映射：先读取流式响应体，避免 ResponseNotRead 吞掉上游报错细节。"""
    if 200 <= response.status_code < 300:
        return
    try:
        await response.aread()
    except Exception:
        pass
    snippet = ""
    try:
        snippet = response.text[:240]
    except Exception:
        snippet = ""
    raise _build_http_error(response, provider_id, api_name, snippet)


_RETRYABLE_INLINE_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_RETRYABLE_INLINE_CODES: frozenset[str] = frozenset({
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "INTERNAL",
    "DEADLINE_EXCEEDED",
    "RATE_LIMIT_EXCEEDED",
    "RATE_LIMIT_ERROR",
    "SERVER_ERROR",
    "API_ERROR",
    "OVERLOADED",
    "OVERLOADED_ERROR",
})
_NON_RETRYABLE_INLINE_CODES: frozenset[str] = frozenset({
    "INVALID_ARGUMENT",
    "INVALID_REQUEST_ERROR",
    "BAD_REQUEST",
    "FAILED_PRECONDITION",
    "PERMISSION_DENIED",
    "PERMISSION_ERROR",
    "UNAUTHENTICATED",
    "AUTHENTICATION_ERROR",
    "INVALID_API_KEY",
    "INSUFFICIENT_QUOTA",
    "BILLING_HARD_LIMIT_REACHED",
    "NOT_FOUND",
    "NOT_FOUND_ERROR",
    "MODEL_NOT_FOUND",
    "REQUEST_TOO_LARGE",
    "CONTEXT_LENGTH_EXCEEDED",
    "CONTENT_FILTER",
})

_INLINE_CODE_TO_STATUS: dict[str, int] = {
    "RESOURCE_EXHAUSTED": 429,
    "RATE_LIMIT_EXCEEDED": 429,
    "RATE_LIMIT_ERROR": 429,
    "INSUFFICIENT_QUOTA": 402,
    "BILLING_HARD_LIMIT_REACHED": 402,
    "AUTHENTICATION_ERROR": 401,
    "INVALID_API_KEY": 401,
    "UNAUTHENTICATED": 401,
    "PERMISSION_ERROR": 403,
    "PERMISSION_DENIED": 403,
    "MODEL_NOT_FOUND": 404,
    "NOT_FOUND": 404,
    "NOT_FOUND_ERROR": 404,
    "REQUEST_TOO_LARGE": 413,
    "INVALID_REQUEST_ERROR": 400,
    "INVALID_ARGUMENT": 400,
    "BAD_REQUEST": 400,
    "FAILED_PRECONDITION": 400,
    "CONTEXT_LENGTH_EXCEEDED": 400,
    "CONTENT_FILTER": 400,
    "OVERLOADED": 503,
    "OVERLOADED_ERROR": 503,
    "UNAVAILABLE": 503,
    "DEADLINE_EXCEEDED": 504,
    "INTERNAL": 500,
    "SERVER_ERROR": 500,
    "API_ERROR": 502,
}


def _parse_explicit_http_status(val: Any) -> int | None:
    """从错误码/状态字段提取合法 400..599 ASCII 整数状态码，避免 Unicode 数字如 `²` 触发 ValueError。"""
    if isinstance(val, int) and not isinstance(val, bool) and 400 <= val < 600:
        return val
    if isinstance(val, str) and val.isascii() and val.isdigit():
        num = int(val)
        if 400 <= num < 600:
            return num
    return None


def raise_for_inline_error(payload: Mapping[str, Any], provider_id: str, api_name: str) -> None:
    """检查 HTTP 200 响应或 SSE 帧顶层内联 `{"error": ...}` 并映射为结构化 LlmError。"""
    raw_err = payload.get("error")
    if not raw_err:
        return
    if isinstance(raw_err, Mapping):
        raw_code = raw_err.get("code")
        raw_status = raw_err.get("status")
        raw_type = raw_err.get("type")
        err_msg = str(
            raw_err.get("message")
            or f"供应商 {provider_id}（{api_name}）返回内联错误: {raw_code or raw_status or 'unknown'}"
        )
        explicit_status = _parse_explicit_http_status(raw_code)
        if explicit_status is None:
            explicit_status = _parse_explicit_http_status(raw_status)

        code_upper = str(raw_code or raw_status or raw_type or "").strip().upper()
        type_upper = str(raw_type or "").strip().upper()
        status_upper = str(raw_status or "").strip().upper()
        # 若网关未给出数字 HTTP 码，依据标准错误码/类型映射合理状态码
        if explicit_status is None:
            for candidate in (code_upper, type_upper, status_upper):
                if candidate in _INLINE_CODE_TO_STATUS:
                    explicit_status = _INLINE_CODE_TO_STATUS[candidate]
                    break
        status_code = explicit_status if explicit_status is not None else 502

        known_codes = {code_upper, type_upper, status_upper} - {""}
        if known_codes & _NON_RETRYABLE_INLINE_CODES or (
            explicit_status is not None and 400 <= explicit_status < 500 and explicit_status not in (408, 429)
        ):
            retryable = False
        elif (
            (explicit_status is not None and explicit_status in _RETRYABLE_INLINE_STATUSES)
            or bool(known_codes & _RETRYABLE_INLINE_CODES)
        ):
            retryable = True
        else:
            retryable = False
        err_code = str(raw_code or raw_status or raw_type or "UPSTREAM_INLINE_ERROR")
    else:
        err_code = "UPSTREAM_INLINE_ERROR"
        err_msg = str(raw_err)
        status_code = 502
        retryable = False
    raise LlmError(err_code, err_msg, status_code=status_code, retryable=retryable)


@contextlib.contextmanager
def map_httpx_errors(provider_id: str, model_id: str, *, stream: bool = False) -> Iterator[None]:
    """统一将 httpx 超时/断流/网络异常映射为结构化 LlmError（保持精确错误码与可重试语义）。"""
    try:
        yield
    except httpx.TimeoutException as exc:
        raise LlmError("LLM_TIMEOUT", f"请求 {model_id} 超时", status_code=504, retryable=True) from exc
    except httpx.StreamError as exc:
        msg = f"读取 {provider_id} {'流式响应' if stream else '响应流'}中断: {exc}"
        raise LlmError("LLM_STREAM_ERROR", msg, status_code=503, retryable=True) from exc
    except httpx.RequestError as exc:
        raise LlmError("LLM_NETWORK_ERROR", f"连接 {provider_id} 失败: {exc}", status_code=503, retryable=True) from exc


def parse_json_object(response: httpx.Response, provider_id: str) -> dict[str, Any]:
    """解析并校验响应体为 JSON 对象，格式非法或非对象时抛出 LLM_INVALID_JSON。"""
    try:
        data = response.json()
    except ValueError as exc:
        raise LlmError(
            "LLM_INVALID_JSON",
            f"{provider_id} 返回非合法 JSON 响应体: {exc}",
            status_code=502,
            retryable=True,
        ) from exc
    if not isinstance(data, dict):
        raise LlmError(
            "LLM_INVALID_JSON",
            f"{provider_id} 返回非 JSON 对象响应体: {type(data).__name__}",
            status_code=502,
            retryable=True,
        )
    return data


def parse_tool_arguments(raw_input: Any) -> tuple[dict[str, Any], str]:
    """统一解析工具调用原始入参（字典、JSON 字符串或其他值），非字典或损坏 JSON 保留 `_raw`。"""
    if isinstance(raw_input, dict):
        return raw_input, json.dumps(raw_input, ensure_ascii=False)
    if raw_input is None or raw_input == "":
        return {}, ""
    if not isinstance(raw_input, str):
        raw_text = json.dumps(raw_input, ensure_ascii=False)
        return {"_raw": raw_text}, raw_text
    raw_text = raw_input
    if not raw_text.strip():
        return {}, raw_text
    try:
        loaded = json.loads(raw_text)
        return (loaded if isinstance(loaded, dict) else {"_raw": raw_text}), raw_text
    except json.JSONDecodeError:
        return {"_raw": raw_text}, raw_text


def parse_openai_ping_models(payload: Mapping[str, Any]) -> tuple[str, ...]:
    """解析标准 OpenAI 兼容 `/models` 响应体（`data[].id`）。"""
    raw_data = payload.get("data")
    if not isinstance(raw_data, list):
        return ()
    return tuple(str(it["id"]) for it in raw_data if isinstance(it, Mapping) and it.get("id"))


def parse_gemini_ping_models(payload: Mapping[str, Any]) -> tuple[str, ...]:
    """解析 Google Gemini `/models` 响应体（`models[].name` 剥离 `models/` 前缀）。"""
    raw_gemini_models = payload.get("models")
    if isinstance(raw_gemini_models, list):
        return tuple(
            n
            for it in raw_gemini_models
            if isinstance(it, Mapping)
            and it.get("name")
            and (n := str(it["name"]).removeprefix("models/"))
        )
    return parse_openai_ping_models(payload)


def parse_default_ping_models(payload: Mapping[str, Any]) -> tuple[str, ...]:
    """默认探活响应解析（兼容 OpenAI `data[].id` 与 Gemini `models[].name` 两种格式）。"""
    openai_models = parse_openai_ping_models(payload)
    if openai_models:
        return openai_models
    return parse_gemini_ping_models(payload)


async def default_ping(
    *,
    client: httpx.AsyncClient,
    provider: ProviderConfig,
    model: ModelSpec,
    preset: ProviderPreset | None = None,
    timeout_sec: float | None = None,
    extra_headers: Mapping[str, str] | None = None,
    extra_params: Mapping[str, str] | None = None,
    parse_models: Callable[[Mapping[str, Any]], tuple[str, ...]] | None = None,
) -> PingResult:
    """通用 `/models` 只读探活实现（Fail-Open，可供路由器与各协议适配器复用）。"""
    from tidaltolabs.agent_llm.presets import resolve_azure_api_version

    base = provider.base_url.rstrip("/")
    explicit = model.compat.get("models_endpoint_path") or (preset.models_endpoint_path if preset else None)
    if explicit:
        path = str(explicit)
        if not path.startswith("/"):
            path = f"/{path}"
    else:
        path = "/models" if base.endswith("/v1") else "/v1/models"
    url = f"{base}{path}"
    headers = build_request_headers(provider, extra=extra_headers or None)
    params = provider.auth.build_query_params()
    if extra_params:
        params.update(extra_params)
    preset_id = preset.id if preset is not None else ""
    if (preset_id == "azure" or "openai.azure.com" in base.lower()) and "api-version" not in params:
        params["api-version"] = resolve_azure_api_version(provider, preset)
    eff_timeout = max(0.2, float(timeout_sec)) if timeout_sec is not None else (provider.timeout_ms / 1000.0)
    started = time.monotonic()

    def _fail(code: str) -> PingResult:
        return PingResult(
            ok=False,
            model=model.model_name,
            latency_ms=int((time.monotonic() - started) * 1000),
            error_code=code,
        )

    try:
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

    parser = parse_models or parse_default_ping_models
    models_tuple = parser(payload) if isinstance(payload, Mapping) else ()
    return PingResult(
        ok=True,
        model=model.model_name,
        models=models_tuple,
        model_available=model.model_name in models_tuple,
        latency_ms=latency_ms,
    )


class BaseChatWireAdapter:
    """内置对话适配器基类：统一管理 RegistryBundle 并复用五步请求装配入口。"""

    def __init__(
        self,
        *,
        registries: RegistryBundle | None = None,
        capability_registry: ModelCapabilityRegistry | None = None,
        preset_registry: ProviderPresetRegistry | None = None,
        transform_registry: RequestTransformRegistry | None = None,
        handoff_policy: HandoffPolicy | None = None,
    ) -> None:
        from tidaltolabs.agent_llm.assembly import resolve_registry_bundle

        self._registries = resolve_registry_bundle(
            registries,
            capability_registry=capability_registry,
            preset_registry=preset_registry,
            transform_registry=transform_registry,
        )
        self._handoff_policy: HandoffPolicy | None = handoff_policy

    @property
    def _capability_registry(self) -> ModelCapabilityRegistry:
        return self._registries.capability_registry

    @_capability_registry.setter
    def _capability_registry(self, value: ModelCapabilityRegistry) -> None:
        from dataclasses import replace

        self._registries = replace(self._registries, capability_registry=value)

    @property
    def _preset_registry(self) -> ProviderPresetRegistry:
        return self._registries.preset_registry

    @_preset_registry.setter
    def _preset_registry(self, value: ProviderPresetRegistry) -> None:
        from dataclasses import replace

        self._registries = replace(self._registries, preset_registry=value)

    @property
    def _transform_registry(self) -> RequestTransformRegistry:
        return self._registries.transform_registry

    @_transform_registry.setter
    def _transform_registry(self, value: RequestTransformRegistry) -> None:
        from dataclasses import replace

        self._registries = replace(self._registries, transform_registry=value)

    def _assemble_request(
        self,
        *,
        provider: ProviderConfig,
        model: ModelSpec,
        messages: Sequence[LlmMessage | Any],
        tools: Sequence[dict[str, Any]],
        options: ChatOptions | None,
        stream: bool,
        handoff_policy: HandoffPolicy | None = None,
    ) -> AssembledRequest:
        from tidaltolabs.agent_llm.assembly import assemble_chat_request

        eff_handoff = handoff_policy if handoff_policy is not None else getattr(self, "_handoff_policy", None)
        return assemble_chat_request(
            provider=provider,
            model=model,
            messages=messages,
            tools=tools,
            options=options,
            stream=stream,
            registries=self._registries,
            adapter=self,
            handoff_policy=eff_handoff,
        )

    def build_ping_headers(self, provider: ProviderConfig, model: ModelSpec) -> dict[str, str]:
        """构造探活附加请求头；子适配器可覆写以注入协议专属头。"""
        del provider, model
        return {}

    def build_ping_params(
        self,
        provider: ProviderConfig,
        model: ModelSpec,
        preset: ProviderPreset | None = None,
    ) -> dict[str, str]:
        """构造探活附加查询参数；子适配器可覆写以注入协议专属参数。"""
        del provider, model, preset
        return {}

    def parse_ping_models(self, payload: Mapping[str, Any]) -> tuple[str, ...]:
        """解析 `/models` 探活响应体中的模型列表；默认兼容 OpenAI/Gemini 格式。"""
        return parse_default_ping_models(payload)

    async def ping(
        self,
        *,
        client: httpx.AsyncClient,
        provider: ProviderConfig,
        model: ModelSpec,
        preset: ProviderPreset | None = None,
        timeout_sec: float | None = None,
    ) -> PingResult:
        """执行 `/models` 只读探活（Fail-Open）；子适配器可覆写以定制协议探活逻辑。"""
        eff_preset = preset if preset is not None else self._preset_registry.detect(provider)
        return await default_ping(
            client=client,
            provider=provider,
            model=model,
            preset=eff_preset,
            timeout_sec=timeout_sec,
            extra_headers=self.build_ping_headers(provider, model),
            extra_params=self.build_ping_params(provider, model, eff_preset),
            parse_models=self.parse_ping_models,
        )


class ChatWireAdapter(Protocol):
    """对话协议适配器接口。"""

    def stream(
        self,
        *,
        client: httpx.AsyncClient,
        provider: ProviderConfig,
        model: ModelSpec,
        messages: Sequence[LlmMessage | Any],
        tools: Sequence[dict[str, Any]] = (),
        options: ChatOptions | None = None,
    ) -> AsyncIterator[ChatStreamChunk]: ...

    async def complete(
        self,
        *,
        client: httpx.AsyncClient,
        provider: ProviderConfig,
        model: ModelSpec,
        messages: Sequence[LlmMessage | Any],
        tools: Sequence[dict[str, Any]] = (),
        options: ChatOptions | None = None,
    ) -> ChatResponse: ...


class DecisionWireAdapter(Protocol):
    """System 1 决策协议适配器接口。"""

    async def decide(
        self,
        *,
        client: httpx.AsyncClient,
        provider: ProviderConfig,
        model: ModelSpec,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, DecisionQuestion],
        min_label_mass: float | None = None,
        router_resolver: Callable[[str], Any] | None = None,
        timeout_sec: float | None = None,
    ) -> DecisionResult: ...


class EmbeddingWireAdapter(Protocol):
    """向量协议适配器接口。"""

    async def embed(
        self,
        *,
        client: httpx.AsyncClient,
        provider: ProviderConfig,
        model: ModelSpec,
        texts: Sequence[str],
        dimensions: int | None = None,
    ) -> EmbeddingResult: ...


class RerankWireAdapter(Protocol):
    """精排协议适配器接口。"""

    async def rerank(
        self,
        *,
        client: httpx.AsyncClient,
        provider: ProviderConfig,
        model: ModelSpec,
        query: str,
        documents: Sequence[str],
        top_n: int | None = None,
    ) -> RerankResult: ...
