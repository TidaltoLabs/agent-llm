"""OpenAI Responses API (`/responses`) 适配器（接入统一装配与标准化响应）。"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from tidaltolabs.agent_llm.adapters.base import (
    raise_for_http_error,
    raise_for_http_error_async,
)
from tidaltolabs.agent_llm.assembly import (
    DEFAULT_TRANSFORM_REGISTRY,
    RequestTransformRegistry,
    assemble_chat_request,
)
from tidaltolabs.agent_llm.capabilities import DEFAULT_CAPABILITY_REGISTRY, ModelCapabilityRegistry
from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY, ProviderPresetRegistry
from tidaltolabs.agent_llm.streaming import iter_sse_events
from tidaltolabs.agent_llm.types import (
    ChatOptions,
    ChatResponse,
    ChatStreamChunk,
    LlmMessage,
    ModelSpec,
    ProviderConfig,
    TokenUsage,
    ToolCall,
)


class OpenAiResponsesAdapter:
    """OpenAI `/v1/responses` 流式与非流式适配器。"""

    def __init__(
        self,
        *,
        capability_registry: ModelCapabilityRegistry | None = None,
        preset_registry: ProviderPresetRegistry | None = None,
        transform_registry: RequestTransformRegistry | None = None,
    ) -> None:
        self._capability_registry = capability_registry or DEFAULT_CAPABILITY_REGISTRY
        self._preset_registry = preset_registry or DEFAULT_PRESET_REGISTRY
        self._transform_registry = transform_registry or DEFAULT_TRANSFORM_REGISTRY

    @staticmethod
    def _extract_usage(raw: dict[str, Any] | None) -> TokenUsage:
        if not isinstance(raw, dict):
            return TokenUsage()
        prompt_tokens = int(raw.get("input_tokens") or 0)
        completion_tokens = int(raw.get("output_tokens") or 0)
        total_tokens = int(raw.get("total_tokens") or (prompt_tokens + completion_tokens))
        details = raw.get("input_tokens_details")
        cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
        cached = max(0, min(cached, prompt_tokens)) if prompt_tokens > 0 else max(0, cached)
        out_details = raw.get("output_tokens_details")
        reasoning_tokens = (
            int(out_details.get("reasoning_tokens") or 0)
            if isinstance(out_details, dict)
            else 0
        )
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached,
            reasoning_tokens=max(0, reasoning_tokens),
        )

    @staticmethod
    def _resolve_finish_reason(
        resp_obj: dict[str, Any],
        tool_calls: list[ToolCall],
        *,
        force_incomplete: bool = False,
    ) -> str:
        status = str(resp_obj.get("status") or "").lower()
        if force_incomplete or status == "incomplete":
            details = resp_obj.get("incomplete_details")
            reason = str(details.get("reason") or "") if isinstance(details, dict) else ""
            return reason or "max_output_tokens"
        return "tool_calls" if tool_calls else "stop"

    async def stream(
        self,
        *,
        client: httpx.AsyncClient,
        provider: ProviderConfig,
        model: ModelSpec,
        messages: Sequence[LlmMessage | Any],
        tools: Sequence[dict[str, Any]] = (),
        options: ChatOptions | None = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        started = time.monotonic()
        assembled = assemble_chat_request(
            provider=provider,
            model=model,
            messages=messages,
            tools=tools,
            options=options,
            stream=True,
            capability_registry=self._capability_registry,
            preset_registry=self._preset_registry,
            transform_registry=self._transform_registry,
        )
        usage = TokenUsage()
        tool_calls: list[ToolCall] = []
        finish_reason_override: str | None = None

        try:
            async with client.stream(
                "POST",
                assembled.url,
                headers=assembled.headers,
                params=assembled.params,
                json=assembled.body,
                timeout=provider.timeout_ms / 1000.0,
            ) as resp:
                await raise_for_http_error_async(resp, provider.id, model.api)
                async for ev_name, payload in iter_sse_events(resp):
                    if payload.get("_done"):
                        break
                    etype = str(payload.get("type") or ev_name)
                    if etype == "response.output_text.delta":
                        delta = str(payload.get("delta") or "")
                        if delta:
                            yield ChatStreamChunk(kind="content_delta", delta=delta)
                    elif etype == "response.reasoning_summary_text.delta":
                        delta = str(payload.get("delta") or "")
                        if delta:
                            yield ChatStreamChunk(kind="thinking_delta", delta=delta)
                    elif etype == "response.output_item.done":
                        item = payload.get("item") or {}
                        if item.get("type") == "function_call":
                            raw_args = str(item.get("arguments") or "")
                            parsed_args = _safe_json_dict(raw_args)
                            tool_calls.append(
                                ToolCall(
                                    id=str(item.get("call_id") or item.get("id") or ""),
                                    name=str(item.get("name") or ""),
                                    arguments=parsed_args,
                                    raw_arguments=raw_args,
                                )
                            )
                    elif etype in ("response.completed", "response.incomplete"):
                        resp_obj = payload.get("response") or {}
                        usage = self._extract_usage(resp_obj.get("usage"))
                        if etype == "response.incomplete" or str(resp_obj.get("status") or "").lower() == "incomplete":
                            finish_reason_override = self._resolve_finish_reason(
                                resp_obj,
                                tool_calls,
                                force_incomplete=(etype == "response.incomplete"),
                            )
        except httpx.TimeoutException as exc:
            raise LlmError("LLM_TIMEOUT", f"请求 {model.id} 超时", status_code=504, retryable=True) from exc
        except httpx.StreamError as exc:
            raise LlmError(
                "LLM_STREAM_ERROR",
                f"读取 {provider.id} 流式响应中断: {exc}",
                status_code=503,
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise LlmError(
                "LLM_NETWORK_ERROR",
                f"连接 {provider.id} 失败: {exc}",
                status_code=503,
                retryable=True,
            ) from exc

        yield ChatStreamChunk(
            kind="done",
            tool_calls=tuple(tool_calls),
            finish_reason=finish_reason_override or ("tool_calls" if tool_calls else "stop"),
            usage=usage,
            latency_ms=int((time.monotonic() - started) * 1000),
        )

    async def complete(
        self,
        *,
        client: httpx.AsyncClient,
        provider: ProviderConfig,
        model: ModelSpec,
        messages: Sequence[LlmMessage | Any],
        tools: Sequence[dict[str, Any]] = (),
        options: ChatOptions | None = None,
    ) -> ChatResponse:
        started = time.monotonic()
        assembled = assemble_chat_request(
            provider=provider,
            model=model,
            messages=messages,
            tools=tools,
            options=options,
            stream=False,
            capability_registry=self._capability_registry,
            preset_registry=self._preset_registry,
            transform_registry=self._transform_registry,
        )

        try:
            resp = await client.post(
                assembled.url,
                headers=assembled.headers,
                params=assembled.params,
                json=assembled.body,
                timeout=provider.timeout_ms / 1000.0,
            )
            raise_for_http_error(resp, provider.id, model.api)
            data = resp.json()
        except httpx.TimeoutException as exc:
            raise LlmError("LLM_TIMEOUT", f"请求 {model.id} 超时", status_code=504, retryable=True) from exc
        except httpx.StreamError as exc:
            raise LlmError(
                "LLM_STREAM_ERROR",
                f"读取 {provider.id} 响应流中断: {exc}",
                status_code=503,
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise LlmError(
                "LLM_NETWORK_ERROR",
                f"连接 {provider.id} 失败: {exc}",
                status_code=503,
                retryable=True,
            ) from exc
        except ValueError as exc:
            raise LlmError(
                "LLM_INVALID_JSON",
                f"{provider.id} 返回非合法 JSON 响应体: {exc}",
                status_code=502,
                retryable=True,
            ) from exc

        if not isinstance(data, dict):
            raise LlmError(
                "LLM_INVALID_JSON",
                f"{provider.id} 返回非 JSON 对象响应体: {type(data).__name__}",
                status_code=502,
                retryable=True,
            )

        texts: list[str] = []
        thinkings: list[str] = []
        tcs: list[ToolCall] = []
        for item in data.get("output") or ():
            itype = item.get("type")
            if itype == "message":
                for part in item.get("content") or ():
                    if part.get("type") == "output_text":
                        texts.append(str(part.get("text") or ""))
            elif itype == "reasoning":
                for part in item.get("summary") or ():
                    if isinstance(part, dict) and part.get("text"):
                        thinkings.append(str(part["text"]))
            elif itype == "function_call":
                raw_args = str(item.get("arguments") or "")
                tcs.append(
                    ToolCall(
                        id=str(item.get("call_id") or item.get("id") or ""),
                        name=str(item.get("name") or ""),
                        arguments=_safe_json_dict(raw_args),
                        raw_arguments=raw_args,
                    )
                )

        return ChatResponse(
            content="".join(texts),
            thinking="\n".join(thinkings),
            tool_calls=tuple(tcs),
            finish_reason=self._resolve_finish_reason(data, tcs),
            model=str(data.get("model") or model.model_name),
            usage=self._extract_usage(data.get("usage")),
            latency_ms=int((time.monotonic() - started) * 1000),
            api=model.api,
            diagnostics=assembled.diagnostics,
        )


def _safe_json_dict(raw: str) -> dict[str, Any]:
    if not raw.strip():
        return {}
    try:
        loaded = json.loads(raw)
        return loaded if isinstance(loaded, dict) else {"_raw": raw}
    except json.JSONDecodeError:
        return {"_raw": raw}
