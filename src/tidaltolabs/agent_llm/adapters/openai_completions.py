"""OpenAI Chat Completions 协议适配器（接入统一五步装配，覆盖主流商用与开源兼容网关）。"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal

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
from tidaltolabs.agent_llm.capabilities import (
    DEFAULT_CAPABILITY_REGISTRY,
    ModelCapabilityRegistry,
)
from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY, ProviderPresetRegistry
from tidaltolabs.agent_llm.streaming import (
    ThinkTagStreamParser,
    ToolCallAccumulator,
    iter_sse_events,
    split_think_content,
)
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


class OpenAiCompletionsAdapter:
    """标准 `/chat/completions` 适配器，吸收五步统一装配、参数治理与推理流字段差异。"""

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
    def _extract_content_parts(raw: Any) -> str:
        """提取字符串或 OpenAI 多段 list 形态的文本内容。"""
        if isinstance(raw, str):
            return raw
        if isinstance(raw, list):
            parts: list[str] = []
            for item in raw:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    itype = item.get("type")
                    text_val = item.get("text")
                    if (itype == "text" or itype is None) and isinstance(text_val, str):
                        parts.append(text_val)
            return "".join(parts)
        return ""

    @staticmethod
    def _extract_reasoning_text(obj: dict[str, Any], field_mode: str) -> str:
        if field_mode == "reasoning_content":
            val = obj.get("reasoning_content")
            if isinstance(val, str) and val:
                return val
        elif field_mode == "reasoning":
            val = obj.get("reasoning")
            if isinstance(val, str) and val:
                return val
        elif field_mode == "both":
            val = obj.get("reasoning_content") or obj.get("reasoning")
            if isinstance(val, str) and val:
                return val
        # OpenRouter 等部分网关会用 reasoning_details 数组返回推理片段
        details = obj.get("reasoning_details")
        if field_mode in ("reasoning", "both") and isinstance(details, list):
            parts = [
                str(d.get("text") or d.get("summary") or "")
                for d in details
                if isinstance(d, dict)
            ]
            joined = "".join(p for p in parts if p)
            if joined:
                return joined
        return ""

    @staticmethod
    def _extract_usage(raw_usage: dict[str, Any] | None) -> TokenUsage:
        if not isinstance(raw_usage, dict):
            return TokenUsage()
        prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
        completion_tokens = int(raw_usage.get("completion_tokens") or 0)
        total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        details = raw_usage.get("prompt_tokens_details")
        raw_cached: Any = None
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            raw_cached = details.get("cached_tokens")
        elif raw_usage.get("cached_tokens") is not None:
            raw_cached = raw_usage.get("cached_tokens")
        elif raw_usage.get("prompt_cache_hit_tokens") is not None:
            raw_cached = raw_usage.get("prompt_cache_hit_tokens")
        cached = int(raw_cached or 0)
        cached = max(0, min(cached, prompt_tokens)) if prompt_tokens > 0 else max(0, cached)

        comp_details = raw_usage.get("completion_tokens_details")
        reasoning_tokens = (
            int(comp_details.get("reasoning_tokens") or 0)
            if isinstance(comp_details, dict)
            else 0
        )
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached,
            reasoning_tokens=max(0, reasoning_tokens),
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

        think_parser = ThinkTagStreamParser()
        tc_acc = ToolCallAccumulator()
        usage = TokenUsage()
        finish_reason = "stop"
        extract_mode = assembled.reasoning_extract_mode
        eff_reasoning_field = assembled.effective_reasoning_field
        resolved_cap = assembled.resolved_capability
        allow_fallback = resolved_cap.reasoning_fallback_into_content if resolved_cap else False
        saw_structured_reasoning = False
        saw_content = False
        thinking_buf: list[str] = []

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
                    if payload.get("_done"):
                        break
                    raise_for_inline_error(payload, provider.id, model.api)
                    if isinstance(payload.get("usage"), dict):
                        usage = self._extract_usage(payload["usage"])
                    choices = payload.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                    delta = choice.get("delta") or {}

                    if extract_mode != "none":
                        r_delta = self._extract_reasoning_text(delta, eff_reasoning_field)
                        if r_delta:
                            if not saw_structured_reasoning:
                                # 首次收到结构化推理增量时先冲刷此前 <think> 缓冲避免内容乱序丢失
                                for kind, piece in think_parser.flush():
                                    ev_kind: Literal["thinking_delta", "content_delta"] = (
                                        "thinking_delta" if kind == "thinking" else "content_delta"
                                    )
                                    if ev_kind == "thinking_delta":
                                        thinking_buf.append(piece)
                                    elif piece:
                                        saw_content = True
                                    yield ChatStreamChunk(kind=ev_kind, delta=piece)
                                saw_structured_reasoning = True
                            thinking_buf.append(r_delta)
                            yield ChatStreamChunk(kind="thinking_delta", delta=r_delta)

                    c_delta = self._extract_content_parts(delta.get("content"))
                    if c_delta:
                        use_think_tag = extract_mode in ("auto", "think_tag") or (
                            extract_mode in ("reasoning_content", "reasoning", "both")
                            and not saw_structured_reasoning
                        )
                        if use_think_tag:
                            for kind, piece in think_parser.feed(c_delta):
                                ev_kind = "thinking_delta" if kind == "thinking" else "content_delta"
                                if ev_kind == "thinking_delta":
                                    thinking_buf.append(piece)
                                elif piece:
                                    saw_content = True
                                yield ChatStreamChunk(kind=ev_kind, delta=piece)
                        else:
                            saw_content = True
                            yield ChatStreamChunk(kind="content_delta", delta=c_delta)

                    if isinstance(delta.get("tool_calls"), list):
                        tc_acc.feed_delta(delta["tool_calls"])

        for kind, piece in think_parser.flush():
            flush_kind: Literal["thinking_delta", "content_delta"] = (
                "thinking_delta" if kind == "thinking" else "content_delta"
            )
            if flush_kind == "thinking_delta":
                thinking_buf.append(piece)
            elif piece:
                saw_content = True
            yield ChatStreamChunk(kind=flush_kind, delta=piece)

        built_calls = tc_acc.build()
        if not saw_content and not built_calls and thinking_buf and allow_fallback:
            yield ChatStreamChunk(kind="content_delta", delta="".join(thinking_buf))

        yield ChatStreamChunk(
            kind="done",
            tool_calls=built_calls,
            finish_reason=finish_reason,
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

        choices = data.get("choices") or []
        first = choices[0] if choices else {}
        msg = first.get("message") or {}
        raw_content = self._extract_content_parts(msg.get("content"))
        extract_mode = assembled.reasoning_extract_mode
        eff_reasoning_field = assembled.effective_reasoning_field
        raw_reasoning = (
            "" if extract_mode == "none" else self._extract_reasoning_text(msg, eff_reasoning_field)
        )
        use_think_tag = extract_mode in ("auto", "think_tag") or (
            extract_mode in ("reasoning_content", "reasoning", "both") and not raw_reasoning
        )
        if use_think_tag:
            tag_thinking, clean_content = split_think_content(raw_content)
        else:
            tag_thinking, clean_content = "", raw_content
        thinking = raw_reasoning or tag_thinking

        parsed_calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or ():
            fn = tc.get("function") or {}
            raw_args = str(fn.get("arguments") or "")
            args_dict: dict[str, Any] = {}
            if raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        args_dict = loaded
                    else:
                        args_dict = {"_raw": raw_args}
                except json.JSONDecodeError:
                    args_dict = {"_raw": raw_args}
            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    arguments=args_dict,
                    raw_arguments=raw_args,
                )
            )

        resolved_cap = assembled.resolved_capability
        allow_fallback = resolved_cap.reasoning_fallback_into_content if resolved_cap else False
        if not clean_content and not parsed_calls and thinking and allow_fallback:
            clean_content = thinking

        return ChatResponse(
            content=clean_content,
            thinking=thinking,
            tool_calls=tuple(parsed_calls),
            finish_reason=str(first.get("finish_reason") or "stop"),
            model=str(data.get("model") or model.model_name),
            usage=self._extract_usage(data.get("usage")),
            latency_ms=int((time.monotonic() - started) * 1000),
            api=model.api,
            diagnostics=assembled.diagnostics,
        )
