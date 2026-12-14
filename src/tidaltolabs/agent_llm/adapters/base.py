"""Wire API 适配器基类、HTTP 客户端构建辅助及可扩展协议注册表。"""

from __future__ import annotations

import contextlib
import math
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from typing import Any, Protocol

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
    """解析上游 Retry-After 响应头（仅支持非负数值秒数）。"""
    raw = response.headers.get("Retry-After") or response.headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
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
    "SERVER_ERROR",
    "OVERLOADED",
    "OVERLOADED_ERROR",
})
_NON_RETRYABLE_INLINE_CODES: frozenset[str] = frozenset({
    "INVALID_ARGUMENT",
    "INVALID_REQUEST_ERROR",
    "PERMISSION_DENIED",
    "UNAUTHENTICATED",
    "NOT_FOUND",
    "CONTEXT_LENGTH_EXCEEDED",
    "CONTENT_FILTER",
})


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
        status_code: int = 502
        if isinstance(raw_code, int) and not isinstance(raw_code, bool) and 400 <= raw_code < 600:
            status_code = raw_code
        elif isinstance(raw_code, str) and raw_code.isdigit() and 400 <= int(raw_code) < 600:
            status_code = int(raw_code)
        elif isinstance(raw_type, str) and raw_type.lower() in {"invalid_request_error", "authentication_error"}:
            status_code = 400 if raw_type.lower() == "invalid_request_error" else 401
        code_upper = str(raw_code or raw_status or raw_type or "").strip().upper()
        if code_upper in _NON_RETRYABLE_INLINE_CODES or (400 <= status_code < 500 and status_code not in (408, 429)):
            retryable = False
        else:
            retryable = status_code in _RETRYABLE_INLINE_STATUSES or code_upper in _RETRYABLE_INLINE_CODES or True
        if code_upper == "RESOURCE_EXHAUSTED" and status_code == 502:
            status_code = 429
        err_code = str(raw_code or raw_status or raw_type or "UPSTREAM_INLINE_ERROR")
    else:
        err_code = "UPSTREAM_INLINE_ERROR"
        err_msg = str(raw_err)
        status_code = 502
        retryable = True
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
