"""OpenAI Responses API (`/responses`) 适配器。"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from tidaltolabs.agent_llm.adapters.base import (
    build_request_headers,
    raise_for_http_error,
    raise_for_http_error_async,
)
from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.handoff import to_openai_responses_input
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

    def _endpoint(self, provider: ProviderConfig, model: ModelSpec) -> str:
        path = str(model.compat.get("endpoint_path") or "/responses")
        if not path.startswith("/"):
            path = f"/{path}"
        return f"{provider.base_url}{path}"

    def _build_body(
        self,
        model: ModelSpec,
        messages: Sequence[LlmMessage | Any],
        tools: Sequence[dict[str, Any]],
        options: ChatOptions | None,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        opts = options or ChatOptions()
        instructions, input_items = to_openai_responses_input(messages)
        body: dict[str, Any] = {
            "model": model.model_name,
            "input": input_items,
            "max_output_tokens": opts.max_tokens or model.max_output_tokens,
            "stream": stream,
        }
        if instructions:
            body["instructions"] = instructions
        if opts.temperature is not None:
            body["temperature"] = opts.temperature
        if opts.top_p is not None:
            body["top_p"] = opts.top_p
        if opts.reasoning_effort:
            body["reasoning"] = {"effort": opts.reasoning_effort}
        if tools:
            mapped_tools: list[dict[str, Any]] = []
            for t in tools:
                raw_fn = t.get("function")
                fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else t
                mapped_tools.append({
                    "type": "function",
                    "name": fn.get("name"),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                })
            body["tools"] = mapped_tools
            if opts.tool_choice is not None:
                body["tool_choice"] = opts.tool_choice
        if opts.extra_params:
            body.update(opts.extra_params)
        return body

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
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached,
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
        url = self._endpoint(provider, model)
        headers = build_request_headers(provider)
        params = provider.auth.build_query_params()
        body = self._build_body(model, messages, tools, options, stream=True)
        usage = TokenUsage()
        tool_calls: list[ToolCall] = []
        finish_reason_override: str | None = None

        try:
            async with client.stream(
                "POST",
                url,
                headers=headers,
                params=params,
                json=body,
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
        url = self._endpoint(provider, model)
        headers = build_request_headers(provider)
        params = provider.auth.build_query_params()
        body = self._build_body(model, messages, tools, options, stream=False)

        try:
            resp = await client.post(
                url,
                headers=headers,
                params=params,
                json=body,
                timeout=provider.timeout_ms / 1000.0,
            )
            raise_for_http_error(resp, provider.id, model.api)
            data = resp.json()
        except httpx.TimeoutException as exc:
            raise LlmError("LLM_TIMEOUT", f"请求 {model.id} 超时", status_code=504, retryable=True) from exc
        except httpx.RequestError as exc:
            raise LlmError(
                "LLM_NETWORK_ERROR",
                f"连接 {provider.id} 失败: {exc}",
                status_code=503,
                retryable=True,
            ) from exc

        texts: list[str] = []
        tcs: list[ToolCall] = []
        for item in data.get("output") or ():
            itype = item.get("type")
            if itype == "message":
                for part in item.get("content") or ():
                    if part.get("type") == "output_text":
                        texts.append(str(part.get("text") or ""))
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
            tool_calls=tuple(tcs),
            finish_reason=self._resolve_finish_reason(data, tcs),
            model=str(data.get("model") or model.model_name),
            usage=self._extract_usage(data.get("usage")),
            latency_ms=int((time.monotonic() - started) * 1000),
        )


def _safe_json_dict(raw: str) -> dict[str, Any]:
    if not raw.strip():
        return {}
    try:
        loaded = json.loads(raw)
        return loaded if isinstance(loaded, dict) else {"_raw": raw}
    except json.JSONDecodeError:
        return {"_raw": raw}
