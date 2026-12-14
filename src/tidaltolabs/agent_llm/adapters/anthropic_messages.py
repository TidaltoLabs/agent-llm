"""Anthropic Messages API (`/v1/messages`) 适配器（接入统一装配，支持思考签名提取与回放）。"""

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
                    if ev_name == "message_start":
                        msg_obj = payload.get("message") or {}
                        usage = self._extract_usage(msg_obj.get("usage"))
                    elif ev_name == "content_block_start":
                        idx = int(payload.get("index", 0))
                        blk = payload.get("content_block") or {}
                        if blk.get("type") == "tool_use":
                            active_blocks[idx] = {
                                "id": str(blk.get("id") or ""),
                                "name": str(blk.get("name") or ""),
                                "raw": "",
                            }
                        elif blk.get("type") == "thinking" and isinstance(blk.get("signature"), str):
                            if blk["signature"]:
                                thinking_sigs.setdefault(idx, []).append(blk["signature"])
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
                                yield ChatStreamChunk(kind="thinking_delta", delta=think_piece)
                        elif dtype == "signature_delta":
                            sig_piece = str(delta.get("signature") or "")
                            if sig_piece:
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
        yield ChatStreamChunk(
            kind="done",
            tool_calls=tuple(tool_calls),
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=int((time.monotonic() - started) * 1000),
            thinking_signature=full_sig,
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
        last_signature: str | None = None
        tcs: list[ToolCall] = []
        for blk in data.get("content") or ():
            btype = blk.get("type")
            if btype == "text":
                texts.append(str(blk.get("text") or ""))
            elif btype == "thinking":
                thinkings.append(str(blk.get("thinking") or ""))
                if isinstance(blk.get("signature"), str) and blk["signature"]:
                    last_signature = blk["signature"]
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
        )
