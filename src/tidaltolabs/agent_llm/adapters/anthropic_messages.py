"""Anthropic Messages API (`/v1/messages`) 适配器（接入统一装配，支持思考签名提取与回放）。"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx

from tidaltolabs.agent_llm.adapters.base import (
    BaseChatWireAdapter,
    map_httpx_errors,
    parse_json_object,
    parse_tool_arguments,
    raise_for_http_error,
    raise_for_http_error_async,
    raise_for_inline_error,
)
from tidaltolabs.agent_llm.assembly import (
    TransformContext,
    clamp_temperature,
    default_endpoint_for_path,
    effective_max_tokens,
    merge_extra_params,
    record_diagnostic,
)
from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.handoff import to_anthropic_messages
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


class AnthropicMessagesAdapter(BaseChatWireAdapter):
    """Anthropic `/v1/messages` 流式与非流式适配器。"""

    def build_endpoint(self, provider: ProviderConfig, model: ModelSpec, *, stream: bool) -> str:
        """构建 Anthropic Messages 端点 URL（兼容 base_url 末尾已含 `/v1` 的中转网关）。"""
        del stream
        base = provider.base_url.rstrip("/")
        msg_path = "/messages" if base.endswith("/v1") else "/v1/messages"
        return default_endpoint_for_path(provider, model, msg_path)

    def build_extra_headers(self, provider: ProviderConfig, model: ModelSpec, *, stream: bool) -> dict[str, str]:
        """若未显式声明，自动注入默认 `anthropic-version` 请求头。"""
        del model, stream
        if any(k.lower() == "anthropic-version" for k in provider.default_headers):
            return {}
        return {"anthropic-version": "2023-06-01"}

    def build_request_body(
        self,
        ctx: TransformContext,
        prepared_msgs: list[LlmMessage],
        tools: Sequence[dict[str, Any]],
        diagnostics: list[str],
    ) -> dict[str, Any]:
        """将统一消息与推理参数装配为 Anthropic Messages 协议请求体。"""
        opts = ctx.options
        use_cache = str(ctx.resolved.compat.get("cache_strategy") or "") == "anthropic_cache_control"
        system_payload, msgs = to_anthropic_messages(
            prepared_msgs,
            enable_cache_control=use_cache,
            handoff_policy=ctx.handoff_policy,
        )
        max_toks = effective_max_tokens(ctx)
        body: dict[str, Any] = {
            "model": ctx.model.model_name,
            "messages": msgs,
            "max_tokens": max_toks,
            "stream": ctx.stream,
        }
        if system_payload is not None:
            body["system"] = system_payload

        thinking_on = opts.enable_thinking is True or (
            opts.enable_thinking is None and opts.thinking_budget_tokens is not None
        )
        if thinking_on:
            raw_budget = 4096 if opts.thinking_budget_tokens is None else int(opts.thinking_budget_tokens)
            budget = raw_budget
            max_out_cap = ctx.resolved.max_output_tokens or ctx.model.max_output_tokens
            if max_out_cap is not None and 0 < max_out_cap <= 1024:
                record_diagnostic(
                    ctx.policy,
                    diagnostics,
                    f"anthropic_thinking_budget_unsatisfiable:{max_out_cap}",
                    f"Anthropic 输出上限 {max_out_cap} <= 1024，无法满足最小扩展思考预算要求，已跳过启用 thinking",
                )
                thinking_on = False
            else:
                if budget < 1024:
                    budget = 1024
                    record_diagnostic(
                        ctx.policy,
                        diagnostics,
                        f"clamped_min_anthropic_thinking_budget:{raw_budget}->1024",
                        f"Anthropic 扩展思考预算最小为 1024，已将 thinking_budget_tokens={raw_budget} 钳制为 1024",
                    )
                if max_toks <= budget:
                    desired_max = budget + 1024
                    if max_out_cap is not None and max_out_cap > 0 and desired_max > max_out_cap:
                        body["max_tokens"] = max_out_cap
                        record_diagnostic(
                            ctx.policy,
                            diagnostics,
                            f"clamped_anthropic_max_tokens:{desired_max}->{max_out_cap}",
                            f"Anthropic max_tokens={desired_max} 超出模型输出上限 {max_out_cap}，已钳制",
                        )
                        if budget >= max_out_cap:
                            orig_budget = budget
                            budget = max(1024, max_out_cap - 1024)
                            record_diagnostic(
                                ctx.policy,
                                diagnostics,
                                f"clamped_anthropic_thinking_budget:{orig_budget}->{budget}",
                                f"Anthropic thinking_budget_tokens={orig_budget} 超出可用输出上限，已钳制为 {budget}",
                            )
                    else:
                        body["max_tokens"] = desired_max
                        diagnostics.append(f"raised_anthropic_max_tokens:{max_toks}->{desired_max}")
                body["thinking"] = {"type": "enabled", "budget_tokens": budget}

        if thinking_on:
            if opts.temperature is not None and abs(float(opts.temperature) - 1.0) < 1e-6:
                body["temperature"] = opts.temperature
            elif opts.temperature is not None:
                record_diagnostic(
                    ctx.policy,
                    diagnostics,
                    "dropped_anthropic_temperature_with_thinking",
                    f"Anthropic 启用扩展思考时要求 temperature=1.0 或省略，已处理 temperature={opts.temperature}",
                )
            if opts.top_p is not None:
                record_diagnostic(
                    ctx.policy,
                    diagnostics,
                    "dropped_anthropic_top_p_with_thinking",
                    "Anthropic 启用扩展思考时不支持 top_p",
                )
        else:
            temp = clamp_temperature(opts.temperature, ctx.resolved, ctx.policy, diagnostics)
            if temp is not None:
                body["temperature"] = temp
            if opts.top_p is not None:
                if temp is not None and bool(ctx.resolved.compat.get("mutually_exclusive_temp_top_p", True)):
                    record_diagnostic(
                        ctx.policy,
                        diagnostics,
                        "dropped_top_p_mutually_exclusive_with_temperature",
                        "Anthropic 禁止同时传 temperature 与 top_p，优先保留 temperature 并忽略 top_p",
                    )
                else:
                    body["top_p"] = opts.top_p

        if opts.top_k is not None:
            if thinking_on:
                record_diagnostic(
                    ctx.policy,
                    diagnostics,
                    "dropped_anthropic_top_k_with_thinking",
                    "Anthropic 启用扩展思考时不支持 top_k",
                )
            else:
                body["top_k"] = opts.top_k
        if opts.stop:
            body["stop_sequences"] = list(opts.stop)

        if opts.response_format is not None:
            rf = opts.response_format
            rf_type = rf.get("type")
            if rf_type == "json_schema" and isinstance(rf.get("json_schema"), Mapping):
                schema = rf["json_schema"].get("schema") or {"type": "object"}
                body["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
            elif rf_type == "json_object":
                body["output_config"] = {"format": {"type": "json_schema", "schema": {"type": "object"}}}
            elif rf_type not in (None, "text"):
                record_diagnostic(
                    ctx.policy,
                    diagnostics,
                    "dropped_unsupported_response_format",
                    f"Anthropic 不支持 response_format.type={rf_type!r}",
                )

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
            if use_cache and mapped:
                mapped[-1]["cache_control"] = {"type": "ephemeral"}
            body["tools"] = mapped
            if opts.tool_choice is not None:
                if opts.tool_choice == "auto":
                    body["tool_choice"] = {"type": "auto"}
                elif opts.tool_choice == "required":
                    if thinking_on:
                        record_diagnostic(
                            ctx.policy,
                            diagnostics,
                            "downgraded_anthropic_tool_choice_with_thinking",
                            "Anthropic 启用扩展思考时不支持 forced tool_choice='required'，已降级为 auto",
                        )
                        body["tool_choice"] = {"type": "auto"}
                    else:
                        body["tool_choice"] = {"type": "any"}
                elif opts.tool_choice == "none":
                    body["tool_choice"] = {"type": "none"}
                elif isinstance(opts.tool_choice, Mapping):
                    fn_meta = opts.tool_choice.get("function")
                    if isinstance(fn_meta, Mapping) and fn_meta.get("name"):
                        if thinking_on:
                            record_diagnostic(
                                ctx.policy,
                                diagnostics,
                                "downgraded_anthropic_tool_choice_with_thinking",
                                f"Anthropic 启用扩展思考时不支持指定工具 {fn_meta['name']!r}，已降级为 auto",
                            )
                            body["tool_choice"] = {"type": "auto"}
                        else:
                            body["tool_choice"] = {"type": "tool", "name": str(fn_meta["name"])}
                    else:
                        body["tool_choice"] = dict(opts.tool_choice)

        merge_extra_params(ctx, body, strip_thinking=(thinking_on or opts.enable_thinking is not None))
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
        assembled = self._assemble_request(
            provider=provider,
            model=model,
            messages=messages,
            tools=tools,
            options=options,
            stream=True,
        )
        usage = TokenUsage()
        finish_reason = "stop"
        active_blocks: dict[int, dict[str, Any]] = {}
        tool_calls: list[ToolCall] = []
        thinking_sigs: dict[int, list[str]] = {}
        thinking_blocks_by_idx: dict[int, dict[str, Any]] = {}
        response_model = model.model_name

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
                        if isinstance(msg_obj, dict) and msg_obj.get("model"):
                            response_model = str(msg_obj["model"])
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
                            parsed, raw_args = parse_tool_arguments(blk_info["raw"])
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
            parsed, raw_args = parse_tool_arguments(blk_info["raw"])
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
            model=response_model,
            api=model.api or "anthropic-messages",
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
        assembled = self._assemble_request(
            provider=provider,
            model=model,
            messages=messages,
            tools=tools,
            options=options,
            stream=False,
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
                args, raw_args = parse_tool_arguments(blk.get("input"))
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
