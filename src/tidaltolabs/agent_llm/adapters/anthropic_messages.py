"""Anthropic Messages API (`/v1/messages`) 适配器，支持原生思考块与缓存断点。"""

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
from tidaltolabs.agent_llm.handoff import to_anthropic_messages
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

    def _endpoint(self, provider: ProviderConfig, model: ModelSpec) -> str:
        path = str(model.compat.get("endpoint_path") or "/v1/messages")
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
        use_cache = str(model.compat.get("cache_strategy") or "") == "anthropic_cache_control"
        system_payload, msgs = to_anthropic_messages(messages, enable_cache_control=use_cache)
        max_toks = opts.max_tokens or model.max_output_tokens
        body: dict[str, Any] = {
            "model": model.model_name,
            "messages": msgs,
            "max_tokens": max_toks,
            "stream": stream,
        }
        if system_payload is not None:
            body["system"] = system_payload
        if opts.top_p is not None and not opts.enable_thinking:
            body["top_p"] = opts.top_p
        if opts.top_k is not None:
            body["top_k"] = opts.top_k
        if opts.enable_thinking:
            budget = opts.thinking_budget_tokens or 4096
            if max_toks <= budget:
                body["max_tokens"] = budget + 1024
            body["thinking"] = {"type": "enabled", "budget_tokens": budget}
            # Anthropic 开启扩展思考时要求 temperature 必须为 1.0 或省略
            if opts.temperature is not None and abs(float(opts.temperature) - 1.0) < 1e-6:
                body["temperature"] = opts.temperature
        elif opts.temperature is not None:
            body["temperature"] = opts.temperature
        if tools:
            mapped: list[dict[str, Any]] = []
            for t in tools:
                raw_fn = t.get("function")
                fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else t
                mapped.append({
                    "name": fn.get("name"),
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
                })
            body["tools"] = mapped
            if opts.tool_choice is not None:
                if opts.tool_choice == "auto":
                    body["tool_choice"] = {"type": "auto"}
                elif opts.tool_choice == "required":
                    body["tool_choice"] = {"type": "any"}
                elif isinstance(opts.tool_choice, dict):
                    fn_meta = opts.tool_choice.get("function")
                    if isinstance(fn_meta, dict) and fn_meta.get("name"):
                        body["tool_choice"] = {"type": "tool", "name": str(fn_meta["name"])}
                    else:
                        body["tool_choice"] = opts.tool_choice
        if opts.extra_params:
            body.update(opts.extra_params)
        return body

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
        url = self._endpoint(provider, model)
        headers = build_request_headers(provider, extra={"anthropic-version": "2023-06-01"})
        body = self._build_body(model, messages, tools, options, stream=True)
        usage = TokenUsage()
        finish_reason = "stop"
        active_blocks: dict[int, dict[str, Any]] = {}
        tool_calls: list[ToolCall] = []

        try:
            async with client.stream(
                "POST",
                url,
                headers=headers,
                json=body,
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

        yield ChatStreamChunk(
            kind="done",
            tool_calls=tuple(tool_calls),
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
        url = self._endpoint(provider, model)
        headers = build_request_headers(provider, extra={"anthropic-version": "2023-06-01"})
        body = self._build_body(model, messages, tools, options, stream=False)

        try:
            resp = await client.post(url, headers=headers, json=body, timeout=provider.timeout_ms / 1000.0)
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
        thinkings: list[str] = []
        tcs: list[ToolCall] = []
        for blk in data.get("content") or ():
            btype = blk.get("type")
            if btype == "text":
                texts.append(str(blk.get("text") or ""))
            elif btype == "thinking":
                thinkings.append(str(blk.get("thinking") or ""))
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
        )
