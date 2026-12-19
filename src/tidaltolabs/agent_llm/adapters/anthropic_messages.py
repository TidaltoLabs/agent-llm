"""Anthropic Messages API (`/v1/messages`) 适配器（接入统一装配，支持思考签名提取与回放）。"""

from __future__ import annotations

import json
import time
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
from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY, ProviderPresetRegistry
from tidaltolabs.agent_llm.streaming import iter_sse_events
from tidaltolabs.agent_llm.types import (
    ChatOptions,
    ChatResponse,
    ChatStreamChunk,
    LlmContentBlock,
    LlmMessage,
    ModelSpec,
    ProviderConfig,
    TokenUsage,
    ToolCall,
)


def _parse_anthropic_tool_input(raw_input: Any) -> tuple[dict[str, Any], str]:
    """统一解析 Anthropic `tool_use` 原始入参（字符串或字典），非字典或损坏 JSON 保留 `_raw`。"""
    if isinstance(raw_input, dict):
        return raw_input, json.dumps(raw_input, ensure_ascii=False)
    if raw_input is None or raw_input == "":
        return {}, ""
    if not isinstance(raw_input, str):
        raw_text = json.dumps(raw_input, ensure_ascii=False)
        return {"_raw": raw_text}, raw_text
    raw_text = raw_input
    parsed: dict[str, Any] = {}
    if raw_text.strip():
        try:
            loaded = json.loads(raw_text)
            parsed = loaded if isinstance(loaded, dict) else {"_raw": raw_text}
        except json.JSONDecodeError:
            parsed = {"_raw": raw_text}
    return parsed, raw_text


class AnthropicMessagesAdapter:
    """Anthropic `/v1/messages` 流式与非流式适配器。"""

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
        inp = int(raw.get("input_tokens") or 0)
        out = int(raw.get("output_tokens") or 0)
        cached = int(raw.get("cache_read_input_tokens") or 0)
        cache_create = int(raw.get("cache_creation_input_tokens") or 0)
        prompt_total = inp + cached + cache_create
        return TokenUsage(
            prompt_tokens=prompt_total,
            completion_tokens=out,
            total_tokens=prompt_total + out,
            cached_tokens=max(0, min(cached, prompt_total)) if prompt_total > 0 else max(0, cached),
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
        finish_reason = "stop"
        active_blocks: dict[int, dict[str, Any]] = {}
        tool_calls: list[ToolCall] = []
        thinking_sigs: dict[int, list[str]] = {}
        thinking_blocks_by_idx: dict[int, dict[str, Any]] = {}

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
                async for ev_name, payload in iter_sse_events(resp, strict_json=True):
                    if ev_name == "message_start":
                        msg_obj = payload.get("message") or {}
                        usage = self._extract_usage(msg_obj.get("usage"))
                    elif ev_name == "content_block_start":
                        idx = int(payload.get("index", 0))
                        blk = payload.get("content_block") or {}
                        btype = blk.get("type")
                        if btype == "tool_use":
                            active_blocks[idx] = {
                                "id": str(blk.get("id") or ""),
                                "name": str(blk.get("name") or ""),
                                "raw": "",
                            }
                        elif btype == "thinking":
                            init_thinking = [str(blk["thinking"])] if blk.get("thinking") else []
                            init_sig = (
                                [str(blk["signature"])]
                                if isinstance(blk.get("signature"), str) and blk["signature"]
                                else []
                            )
                            thinking_blocks_by_idx[idx] = {
                                "type": "thinking",
                                "thinking": init_thinking,
                                "signature": init_sig,
                            }
                            if init_sig:
                                thinking_sigs.setdefault(idx, []).extend(init_sig)
                        elif btype == "redacted_thinking":
                            thinking_blocks_by_idx[idx] = {
                                "type": "redacted_thinking",
                                "data": str(blk.get("data") or ""),
                            }
                    elif ev_name == "content_block_delta":
                        idx = int(payload.get("index", 0))
                        delta = payload.get("delta") or {}
                        dtype = delta.get("type")
                        if dtype == "text_delta":
                            text_piece = str(delta.get("text") or "")
                            if text_piece:
                                yield ChatStreamChunk(kind="content_delta", delta=text_piece)
                        elif dtype == "thinking_delta":
                            think_piece = str(delta.get("thinking") or "")
                            if think_piece:
                                tb = thinking_blocks_by_idx.setdefault(
                                    idx,
                                    {"type": "thinking", "thinking": [], "signature": []},
                                )
                                tb["thinking"].append(think_piece)
                                yield ChatStreamChunk(kind="thinking_delta", delta=think_piece)
                        elif dtype == "signature_delta":
                            sig_piece = str(delta.get("signature") or "")
                            if sig_piece:
                                tb = thinking_blocks_by_idx.setdefault(
                                    idx,
                                    {"type": "thinking", "thinking": [], "signature": []},
                                )
                                tb["signature"].append(sig_piece)
                                thinking_sigs.setdefault(idx, []).append(sig_piece)
                        elif dtype == "input_json_delta" and idx in active_blocks:
                            active_blocks[idx]["raw"] += str(delta.get("partial_json") or "")
                    elif ev_name == "content_block_stop":
                        idx = int(payload.get("index", 0))
                        blk_info = active_blocks.pop(idx, None)
                        if blk_info is not None:
                            parsed, raw_args = _parse_anthropic_tool_input(blk_info["raw"])
                            tool_calls.append(
                                ToolCall(
                                    id=blk_info["id"],
                                    name=blk_info["name"],
                                    arguments=parsed,
                                    raw_arguments=raw_args,
                                )
                            )
                    elif ev_name == "message_delta":
                        delta = payload.get("delta") or {}
                        if delta.get("stop_reason"):
                            finish_reason = str(delta["stop_reason"])
                        if isinstance(payload.get("usage"), dict):
                            u = payload["usage"]
                            out_t = int(u.get("output_tokens") or usage.completion_tokens)
                            usage = TokenUsage(
                                prompt_tokens=usage.prompt_tokens,
                                completion_tokens=out_t,
                                total_tokens=usage.prompt_tokens + out_t,
                                cached_tokens=usage.cached_tokens,
                            )
                    elif ev_name == "error":
                        raw_err = payload.get("error")
                        if isinstance(raw_err, dict):
                            raise_for_inline_error({"error": raw_err}, provider.id, model.api)
                        elif raw_err is not None and str(raw_err).strip():
                            raise LlmError(
                                "anthropic_stream_error",
                                f"{provider.id} Anthropic 流式返回 error 事件: {raw_err}",
                                status_code=502,
                                retryable=False,
                            )
                        elif payload.get("type") or payload.get("message"):
                            raise_for_inline_error(
                                {
                                    "error": {
                                        "type": payload.get("type") or "anthropic_stream_error",
                                        "message": payload.get("message")
                                        or f"{provider.id} Anthropic 流式返回 error 事件",
                                    }
                                },
                                provider.id,
                                model.api,
                            )
                        raise LlmError(
                            "anthropic_stream_error",
                            f"{provider.id} Anthropic 流式返回 error 事件",
                            status_code=502,
                            retryable=False,
                        )

        # 流在 max_tokens 截断或早断时可能未发 content_block_stop，需统一 flush 未闭合 tool_use 块
        for idx in sorted(active_blocks):
            blk_info = active_blocks[idx]
            parsed, raw_args = _parse_anthropic_tool_input(blk_info["raw"])
            tool_calls.append(
                ToolCall(
                    id=blk_info["id"],
                    name=blk_info["name"],
                    arguments=parsed,
                    raw_arguments=raw_args,
                )
            )
        active_blocks.clear()

        full_sig: str | None = None
        if thinking_sigs:
            last_idx = max(thinking_sigs)
            full_sig = "".join(thinking_sigs[last_idx]) or None
        ordered_thinking_blocks: list[LlmContentBlock] = []
        for idx in sorted(thinking_blocks_by_idx):
            entry = thinking_blocks_by_idx[idx]
            if entry["type"] == "redacted_thinking":
                if entry["data"]:
                    ordered_thinking_blocks.append(LlmContentBlock(type="redacted_thinking", data=entry["data"]))
            else:
                t_text = "".join(entry["thinking"])
                t_sig = "".join(entry["signature"]) or None
                if t_text or t_sig:
                    ordered_thinking_blocks.append(
                        LlmContentBlock(type="thinking", thinking=t_text, signature=t_sig)
                    )
        yield ChatStreamChunk(
            kind="done",
            tool_calls=tuple(tool_calls),
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=int((time.monotonic() - started) * 1000),
            thinking_signature=full_sig,
            thinking_blocks=tuple(ordered_thinking_blocks),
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

        texts: list[str] = []
        thinkings: list[str] = []
        thinking_blocks: list[LlmContentBlock] = []
        last_signature: str | None = None
        tcs: list[ToolCall] = []
        for blk in data.get("content") or ():
            btype = blk.get("type")
            if btype == "text":
                texts.append(str(blk.get("text") or ""))
            elif btype == "thinking":
                t_text = str(blk.get("thinking") or "")
                sig_val = str(blk["signature"]) if isinstance(blk.get("signature"), str) and blk["signature"] else None
                thinkings.append(t_text)
                if sig_val:
                    last_signature = sig_val
                if t_text or sig_val:
                    thinking_blocks.append(LlmContentBlock(type="thinking", thinking=t_text, signature=sig_val))
            elif btype == "redacted_thinking":
                redacted_data = str(blk.get("data") or "")
                if redacted_data:
                    thinking_blocks.append(LlmContentBlock(type="redacted_thinking", data=redacted_data))
            elif btype == "tool_use":
                args, raw_args = _parse_anthropic_tool_input(blk.get("input"))
                tcs.append(
                    ToolCall(
                        id=str(blk.get("id") or ""),
                        name=str(blk.get("name") or ""),
                        arguments=args,
                        raw_arguments=raw_args,
                    )
                )

        return ChatResponse(
            content="".join(texts),
            thinking="\n".join(thinkings),
            tool_calls=tuple(tcs),
            finish_reason=str(data.get("stop_reason") or "stop"),
            model=str(data.get("model") or model.model_name),
            usage=self._extract_usage(data.get("usage")),
            latency_ms=int((time.monotonic() - started) * 1000),
            thinking_signature=last_signature,
            api=model.api,
            diagnostics=assembled.diagnostics,
            thinking_blocks=tuple(thinking_blocks),
        )
