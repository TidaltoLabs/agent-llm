"""OpenAI Responses API (`/responses`) 适配器（接入统一装配与标准化响应）。"""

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
    unwrap_reasoning_effort,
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


class OpenAiResponsesAdapter(BaseChatWireAdapter):
    """OpenAI `/v1/responses` 流式与非流式适配器。"""

    def build_endpoint(self, provider: ProviderConfig, model: ModelSpec, *, stream: bool) -> str:
        """构建 Responses API 目标端点 URL。"""
        del stream
        return default_endpoint_for_path(provider, model, "/responses")

    def build_request_body(
        self,
        ctx: TransformContext,
        prepared_msgs: list[LlmMessage],
        tools: Sequence[dict[str, Any]],
        diagnostics: list[str],
    ) -> dict[str, Any]:
        """将统一消息与推理参数装配为 OpenAI Responses 协议请求体。"""
        opts = ctx.options
        instructions, input_items = to_openai_responses_input(prepared_msgs, handoff_policy=ctx.handoff_policy)
        body: dict[str, Any] = {
            "model": ctx.model.model_name,
            "input": input_items,
            "max_output_tokens": effective_max_tokens(ctx),
            "stream": ctx.stream,
        }
        if instructions:
            body["instructions"] = instructions

        reasoning_active = False
        thinking_managed = False
        eff_effort = unwrap_reasoning_effort(opts.reasoning_effort)
        if eff_effort:
            reasoning_obj: dict[str, Any] = {"effort": eff_effort}
            if eff_effort.lower() != "none":
                reasoning_obj["summary"] = "auto"
                reasoning_active = True
            body["reasoning"] = reasoning_obj
            thinking_managed = True
        elif opts.enable_thinking is True:
            body["reasoning"] = {"effort": "medium", "summary": "auto"}
            reasoning_active = True
            thinking_managed = True
        elif opts.enable_thinking is False:
            thinking_managed = True

        temp_blocked = reasoning_active and not bool(
            ctx.resolved.compat.get("supports_temperature_with_thinking", True)
        )
        temp = clamp_temperature(opts.temperature, ctx.resolved, ctx.policy, diagnostics)
        if temp is not None:
            if temp_blocked:
                record_diagnostic(
                    ctx.policy,
                    diagnostics,
                    "dropped_temperature_with_thinking",
                    f"Responses 推理模型 {ctx.model.model_name} 开启思考时不支持 temperature={temp}",
                )
            else:
                body["temperature"] = temp

        if opts.top_p is not None:
            if temp_blocked:
                record_diagnostic(
                    ctx.policy,
                    diagnostics,
                    "dropped_top_p_with_thinking",
                    f"Responses 推理模型 {ctx.model.model_name} 开启思考时不支持 top_p={opts.top_p}",
                )
            else:
                body["top_p"] = opts.top_p

        if opts.top_k is not None:
            record_diagnostic(ctx.policy, diagnostics, "dropped_top_k", "OpenAI Responses API 不支持 top_k")
        if opts.stop:
            record_diagnostic(ctx.policy, diagnostics, "dropped_stop", "OpenAI Responses API 不支持 stop 参数")

        if opts.response_format is not None:
            rf = dict(opts.response_format)
            if rf.get("type") == "json_schema" and isinstance(rf.get("json_schema"), Mapping):
                js = dict(rf["json_schema"])
                text_fmt: dict[str, Any] = {
                    "type": "json_schema",
                    "name": str(js.get("name") or "response_schema"),
                    "schema": js.get("schema") or {"type": "object"},
                }
                if "strict" in js:
                    text_fmt["strict"] = bool(js["strict"])
                body["text"] = {"format": text_fmt}
            else:
                body["text"] = {"format": rf}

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
                if isinstance(opts.tool_choice, Mapping) and isinstance(opts.tool_choice.get("function"), Mapping):
                    body["tool_choice"] = {"type": "function", "name": opts.tool_choice["function"].get("name")}
                else:
                    body["tool_choice"] = opts.tool_choice

        do_strip = thinking_managed and bool(ctx.resolved.compat.get("strip_conflicting_thinking_keys", True))
        nested = ("text",) if do_strip else ("reasoning", "text")
        merge_extra_params(ctx, body, strip_thinking=thinking_managed, nested_keys=nested)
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
        assembled = self._assemble_request(
            provider=provider,
            model=model,
            messages=messages,
            tools=tools,
            options=options,
            stream=True,
        )
        usage = TokenUsage()
        tool_calls: list[ToolCall] = []
        pending_calls: dict[str, dict[str, str]] = {}
        pending_arg_parts: dict[str, list[tuple[int, str]]] = {}
        pending_done_args: set[str] = set()
        order_seq = 0
        call_id_to_item_id: dict[str, str] = {}
        completed_item_ids: set[str] = set()
        completed_call_ids: set[str] = set()
        finish_reason_override: str | None = None
        response_model = model.model_name

        def _append_arg_part(key: str, piece: str) -> None:
            nonlocal order_seq
            if piece:
                order_seq += 1
                pending_arg_parts.setdefault(key, []).append((order_seq, piece))

        def _merge_sorted_parts(
            parts_a: list[tuple[int, str]],
            parts_b: list[tuple[int, str]],
        ) -> list[tuple[int, str]]:
            merged = parts_a + parts_b
            merged.sort(key=lambda item: item[0])
            return merged

        def _resolve_pending_key(raw_item_id: str, raw_call_id: str) -> str:
            if raw_item_id and raw_item_id in pending_calls:
                return raw_item_id
            if raw_call_id and raw_call_id in call_id_to_item_id:
                mapped = call_id_to_item_id[raw_call_id]
                if mapped in pending_calls:
                    return mapped
            if raw_call_id and raw_call_id in pending_calls:
                return raw_call_id
            if raw_item_id:
                return raw_item_id
            if raw_call_id:
                return raw_call_id
            return f"pending_{len(pending_calls)}"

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
                    if payload.get("_done"):
                        break
                    etype = str(payload.get("type") or ev_name)
                    resp_meta = payload.get("response")
                    if isinstance(resp_meta, dict) and resp_meta.get("model"):
                        response_model = str(resp_meta["model"])
                    elif payload.get("model"):
                        response_model = str(payload["model"])
                    if etype == "response.output_text.delta":
                        delta = str(payload.get("delta") or "")
                        if delta:
                            yield ChatStreamChunk(kind="content_delta", delta=delta)
                    elif etype == "response.reasoning_summary_text.delta":
                        delta = str(payload.get("delta") or "")
                        if delta:
                            yield ChatStreamChunk(kind="thinking_delta", delta=delta)
                    elif etype == "response.output_item.added":
                        item = payload.get("item") or {}
                        if isinstance(item, dict) and item.get("type") == "function_call":
                            raw_item_id = str(item.get("id") or payload.get("item_id") or "")
                            raw_call_id = str(item.get("call_id") or "")
                            item_id = raw_item_id or raw_call_id
                            call_id = raw_call_id or item_id
                            if item_id:
                                # 若先收到仅带 call_id 或 item_id 的孤儿 delta，逐分片按到达序号归并迁移至 item_id 槽位
                                orphan_parts = (
                                    pending_arg_parts.pop(call_id, [])
                                    if call_id and call_id != item_id
                                    else []
                                )
                                orphan_done = bool(call_id and call_id != item_id and call_id in pending_done_args)
                                if orphan_done:
                                    pending_done_args.discard(call_id)
                                orphan = (
                                    pending_calls.pop(call_id, None)
                                    if call_id and call_id != item_id
                                    else None
                                )
                                existing = pending_calls.get(item_id)
                                existing_parts = pending_arg_parts.get(item_id, [])
                                existing_done = item_id in pending_done_args
                                init_args = str(item.get("arguments") or "")
                                if init_args:
                                    pending_arg_parts.pop(item_id, None)
                                    pending_done_args.add(item_id)
                                elif existing_done:
                                    init_args = existing["arguments"] if existing else ""
                                    pending_arg_parts.pop(item_id, None)
                                elif orphan_done:
                                    init_args = orphan["arguments"] if orphan else ""
                                    pending_arg_parts.pop(item_id, None)
                                    pending_done_args.add(item_id)
                                else:
                                    merged_parts = _merge_sorted_parts(orphan_parts, existing_parts)
                                    if merged_parts:
                                        pending_arg_parts[item_id] = merged_parts
                                        init_args = "".join(piece for _, piece in merged_parts)
                                    else:
                                        init_args = (orphan["arguments"] if orphan else "") or (
                                            existing["arguments"] if existing else ""
                                        )
                                pending_calls[item_id] = {
                                    "call_id": call_id,
                                    "name": str(
                                        item.get("name")
                                        or (orphan["name"] if orphan else "")
                                        or (existing["name"] if existing else "")
                                    ),
                                    "arguments": init_args,
                                }
                                if call_id:
                                    call_id_to_item_id[call_id] = item_id
                    elif etype == "response.function_call_arguments.delta":
                        raw_item_id = str(payload.get("item_id") or "")
                        raw_call_id = str(payload.get("call_id") or "")
                        slot_key = _resolve_pending_key(raw_item_id, raw_call_id)
                        delta_str = str(payload.get("delta") or "")
                        slot = pending_calls.setdefault(
                            slot_key,
                            {"call_id": raw_call_id or raw_item_id, "name": "", "arguments": ""},
                        )
                        if raw_call_id:
                            call_id_to_item_id[raw_call_id] = slot_key
                            if not slot["call_id"]:
                                slot["call_id"] = raw_call_id
                        # 若已收到权威 arguments.done，则不再将迟到分片拼接覆盖完整参数
                        if slot_key not in pending_done_args:
                            _append_arg_part(slot_key, delta_str)
                            slot["arguments"] += delta_str
                        if delta_str:
                            yield ChatStreamChunk(
                                kind="tool_call_delta",
                                delta=delta_str,
                                tool_calls=(
                                    ToolCall(
                                        id=slot["call_id"] or slot_key,
                                        name=slot["name"],
                                        arguments={},
                                        raw_arguments=delta_str,
                                    ),
                                ),
                            )
                    elif etype == "response.function_call_arguments.done":
                        raw_item_id = str(payload.get("item_id") or "")
                        raw_call_id = str(payload.get("call_id") or "")
                        slot_key = _resolve_pending_key(raw_item_id, raw_call_id)
                        arg_slot = pending_calls.setdefault(
                            slot_key,
                            {"call_id": raw_call_id or raw_item_id, "name": "", "arguments": ""},
                        )
                        if raw_call_id:
                            call_id_to_item_id[raw_call_id] = slot_key
                            if not arg_slot["call_id"]:
                                arg_slot["call_id"] = raw_call_id
                        if payload.get("arguments") is not None:
                            arg_slot["arguments"] = str(payload["arguments"])
                            pending_arg_parts.pop(slot_key, None)
                            pending_done_args.add(slot_key)
                        if payload.get("name"):
                            arg_slot["name"] = str(payload["name"])
                    elif etype == "response.output_item.done":
                        item = payload.get("item") or {}
                        if isinstance(item, dict) and item.get("type") == "function_call":
                            raw_item_id = str(item.get("id") or payload.get("item_id") or "")
                            raw_call_id = str(item.get("call_id") or "")
                            slot_key = _resolve_pending_key(raw_item_id, raw_call_id)
                            done_parts = pending_arg_parts.pop(slot_key, [])
                            done_is_done = slot_key in pending_done_args
                            pending_done_args.discard(slot_key)
                            done_slot = pending_calls.pop(slot_key, None)
                            extra_parts: list[tuple[int, str]] = []
                            extra_is_done = False
                            extra_slot: dict[str, str] | None = None
                            if raw_call_id and raw_call_id != slot_key:
                                extra_parts = pending_arg_parts.pop(raw_call_id, [])
                                extra_is_done = raw_call_id in pending_done_args
                                pending_done_args.discard(raw_call_id)
                                extra_slot = pending_calls.pop(raw_call_id, None)
                            if done_slot is None:
                                done_slot = extra_slot
                            elif extra_slot is not None:
                                # 任一槽位若已通过 arguments.done 给出权威完整参数，则优先使用而不与孤儿分片拼接
                                if done_is_done:
                                    merged_args = done_slot.get("arguments", "")
                                elif extra_is_done:
                                    merged_args = extra_slot.get("arguments", "")
                                else:
                                    merged_parts = _merge_sorted_parts(done_parts, extra_parts)
                                    merged_args = (
                                        "".join(piece for _, piece in merged_parts)
                                        if merged_parts
                                        else (done_slot.get("arguments") or extra_slot.get("arguments", ""))
                                    )
                                done_slot = {
                                    "call_id": done_slot.get("call_id") or extra_slot.get("call_id", ""),
                                    "name": done_slot.get("name") or extra_slot.get("name", ""),
                                    "arguments": merged_args,
                                }
                            call_id = str(
                                raw_call_id or (done_slot["call_id"] if done_slot else "") or raw_item_id or slot_key
                            )
                            fn_name = str(item.get("name") or (done_slot["name"] if done_slot else ""))
                            raw_args = str(
                                item.get("arguments")
                                if item.get("arguments") not in (None, "")
                                else (done_slot["arguments"] if done_slot else "")
                            )
                            tool_calls.append(
                                ToolCall(
                                    id=call_id,
                                    name=fn_name,
                                    arguments=_safe_json_dict(raw_args),
                                    raw_arguments=raw_args,
                                )
                            )
                            if raw_item_id:
                                completed_item_ids.add(raw_item_id)
                            if call_id:
                                completed_call_ids.add(call_id)
                                call_id_to_item_id.pop(call_id, None)
                    elif etype in ("response.completed", "response.incomplete"):
                        resp_obj = payload.get("response") or {}
                        usage = self._extract_usage(resp_obj.get("usage"))
                        if etype == "response.incomplete" or str(resp_obj.get("status") or "").lower() == "incomplete":
                            finish_reason_override = self._resolve_finish_reason(
                                resp_obj,
                                tool_calls,
                                force_incomplete=(etype == "response.incomplete"),
                            )
                    elif etype in ("response.failed", "error"):
                        resp_obj = payload.get("response") or {}
                        err_obj = payload.get("error") or (
                            resp_obj.get("error") if isinstance(resp_obj, dict) else None
                        )
                        if err_obj:
                            raise_for_inline_error({"error": err_obj}, provider.id, model.api)
                        if payload.get("code") or payload.get("message"):
                            raise_for_inline_error(
                                {
                                    "error": {
                                        "code": payload.get("code") or "UPSTREAM_STREAM_ERROR",
                                        "message": payload.get("message")
                                        or f"{provider.id} OpenAI Responses 流式返回失败事件 ({etype})",
                                    }
                                },
                                provider.id,
                                model.api,
                            )
                        raise LlmError(
                            "UPSTREAM_STREAM_ERROR",
                            f"{provider.id} OpenAI Responses 流式返回失败事件 ({etype})",
                            status_code=502,
                            retryable=False,
                        )

        # 流在截断或早断时可能未发 output_item.done， flush 未闭合函数调用
        for item_id, slot in pending_calls.items():
            call_id = slot["call_id"] or item_id
            if item_id in completed_item_ids or (call_id and call_id in completed_call_ids):
                continue
            raw_args = slot["arguments"]
            tool_calls.append(
                ToolCall(
                    id=call_id,
                    name=slot["name"],
                    arguments=_safe_json_dict(raw_args),
                    raw_arguments=raw_args,
                )
            )
        pending_calls.clear()

        yield ChatStreamChunk(
            kind="done",
            tool_calls=tuple(tool_calls),
            finish_reason=finish_reason_override or ("tool_calls" if tool_calls else "stop"),
            usage=usage,
            latency_ms=int((time.monotonic() - started) * 1000),
            model=response_model,
            api=model.api or "openai-responses",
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
        if str(data.get("status") or "").lower() == "failed":
            raise LlmError(
                "UPSTREAM_RESPONSE_FAILED",
                f"{provider.id} OpenAI Responses 返回 status=failed",
                status_code=502,
                retryable=False,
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
    return parse_tool_arguments(raw)[0]
