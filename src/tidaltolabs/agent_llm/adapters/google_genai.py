"""Google Gemini (`generateContent` / `streamGenerateContent`) 适配器（接入统一装配与 thoughtSignature 保真）。"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from tidaltolabs.agent_llm.adapters.base import (
    map_httpx_errors,
    parse_json_object,
    raise_for_http_error,
    raise_for_http_error_async,
    raise_for_inline_error,
)
from tidaltolabs.agent_llm.assembly import (
    DEFAULT_TRANSFORM_REGISTRY,
    RequestTransformRegistry,
    assemble_chat_request,
)
from tidaltolabs.agent_llm.capabilities import DEFAULT_CAPABILITY_REGISTRY, ModelCapabilityRegistry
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
        saw_candidate_finish = False

        with map_httpx_errors(provider.id, model.id, stream=True):
            async with client.stream(
                "POST",
                assembled.url,
                headers=assembled.headers,
                params=assembled.params,
                json=assembled.body,
                timeout=provider.timeout_ms / 1000.0,
            ) as resp:
                await raise_for_http_error_async(resp, provider.id, model.api)
                async for _, payload in iter_sse_events(resp, strict_json=True):
                    raise_for_inline_error(payload, provider.id, model.api)
                    if isinstance(payload.get("usageMetadata"), dict):
                        usage = self._extract_usage(payload["usageMetadata"])
                    prompt_fb = payload.get("promptFeedback")
                    if not saw_candidate_finish and isinstance(prompt_fb, dict) and prompt_fb.get("blockReason"):
                        finish_reason = "content_filter"
                    candidates = payload.get("candidates") or []
                    if not candidates:
                        continue
                    cand = candidates[0]
                    if cand.get("finishReason"):
                        finish_reason = str(cand["finishReason"]).lower()
                        saw_candidate_finish = True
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
                            raw_fc_id = fc.get("id")
                            call_id = str(raw_fc_id) if raw_fc_id else f"call_{uuid.uuid4().hex[:12]}"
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

        with map_httpx_errors(provider.id, model.id):
            resp = await client.post(
                assembled.url,
                headers=assembled.headers,
                params=assembled.params,
                json=assembled.body,
                timeout=provider.timeout_ms / 1000.0,
            )
            raise_for_http_error(resp, provider.id, model.api)
            data = parse_json_object(resp, provider.id)
            raise_for_inline_error(data, provider.id, model.api)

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
                raw_fc_id = fc.get("id")
                call_id = str(raw_fc_id) if raw_fc_id else f"call_{uuid.uuid4().hex[:12]}"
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

        prompt_fb = data.get("promptFeedback")
        raw_finish = cand.get("finishReason")
        if raw_finish:
            finish_reason = str(raw_finish).lower()
        elif isinstance(prompt_fb, dict) and prompt_fb.get("blockReason"):
            finish_reason = "content_filter"
        else:
            finish_reason = "stop"

        return ChatResponse(
            content="".join(texts),
            thinking="\n".join(thinkings),
            tool_calls=tuple(tcs),
            finish_reason=finish_reason,
            model=model.model_name,
            usage=self._extract_usage(data.get("usageMetadata")),
            latency_ms=int((time.monotonic() - started) * 1000),
            thinking_signature=thinking_sig,
            thought_signatures=thought_sigs,
            api=model.api,
            diagnostics=assembled.diagnostics,
        )
