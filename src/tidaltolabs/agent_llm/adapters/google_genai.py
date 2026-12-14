"""Google Gemini (`generateContent` / `streamGenerateContent`) 适配器（接入统一装配与 thoughtSignature 保真）。"""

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


class GoogleGenAiAdapter:
    """Google Gemini / Vertex `generateContent` 流式与非流式适配器。"""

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
    def _extract_usage(meta: dict[str, Any] | None) -> TokenUsage:
        if not isinstance(meta, dict):
            return TokenUsage()
        return TokenUsage(
            prompt_tokens=int(meta.get("promptTokenCount") or 0),
            completion_tokens=int(meta.get("candidatesTokenCount") or 0),
            total_tokens=int(meta.get("totalTokenCount") or 0),
            cached_tokens=int(meta.get("cachedContentTokenCount") or 0),
            reasoning_tokens=int(meta.get("thoughtsTokenCount") or 0),
        )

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
        thought_sigs: dict[str, str] = {}
        thinking_sig: str | None = None
        finish_reason = "stop"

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
                async for _, payload in iter_sse_events(resp):
                    if isinstance(payload.get("usageMetadata"), dict):
                        usage = self._extract_usage(payload["usageMetadata"])
                    candidates = payload.get("candidates") or []
                    if not candidates:
                        continue
                    cand = candidates[0]
                    if cand.get("finishReason"):
                        finish_reason = str(cand["finishReason"]).lower()
                    content = cand.get("content") or {}
                    for part in content.get("parts") or ():
                        if "text" in part:
                            sig = part.get("thoughtSignature")
                            if isinstance(sig, str) and sig:
                                thinking_sig = sig
                            if part["text"]:
                                if part.get("thought"):
                                    yield ChatStreamChunk(kind="thinking_delta", delta=str(part["text"]))
                                else:
                                    yield ChatStreamChunk(kind="content_delta", delta=str(part["text"]))
                        elif "functionCall" in part:
                            fc = part["functionCall"]
                            args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                            call_id = f"call_{len(tool_calls)}"
                            sig = part.get("thoughtSignature")
                            if isinstance(sig, str) and sig:
                                thought_sigs[call_id] = sig
                            tool_calls.append(
                                ToolCall(
                                    id=call_id,
                                    name=str(fc.get("name") or ""),
                                    arguments=args,
                                    raw_arguments=json.dumps(args, ensure_ascii=False),
                                )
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
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=int((time.monotonic() - started) * 1000),
            thinking_signature=thinking_sig,
            thought_signatures=thought_sigs,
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

        candidates = data.get("candidates") or []
        cand = candidates[0] if candidates else {}
        texts: list[str] = []
        thinkings: list[str] = []
        tcs: list[ToolCall] = []
        thought_sigs: dict[str, str] = {}
        thinking_sig: str | None = None
        for part in (cand.get("content") or {}).get("parts") or ():
            if "text" in part:
                sig = part.get("thoughtSignature")
                if isinstance(sig, str) and sig:
                    thinking_sig = sig
                if part.get("thought"):
                    thinkings.append(str(part["text"] or ""))
                else:
                    texts.append(str(part["text"] or ""))
            elif "functionCall" in part:
                fc = part["functionCall"]
                args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                call_id = f"call_{len(tcs)}"
                sig = part.get("thoughtSignature")
                if isinstance(sig, str) and sig:
                    thought_sigs[call_id] = sig
                tcs.append(
                    ToolCall(
                        id=call_id,
                        name=str(fc.get("name") or ""),
                        arguments=args,
                        raw_arguments=json.dumps(args, ensure_ascii=False),
                    )
                )

        return ChatResponse(
            content="".join(texts),
            thinking="\n".join(thinkings),
            tool_calls=tuple(tcs),
            finish_reason=str(cand.get("finishReason") or "stop").lower(),
            model=model.model_name,
            usage=self._extract_usage(data.get("usageMetadata")),
            latency_ms=int((time.monotonic() - started) * 1000),
            thinking_signature=thinking_sig,
            thought_signatures=thought_sigs,
            api=model.api,
            diagnostics=assembled.diagnostics,
        )
