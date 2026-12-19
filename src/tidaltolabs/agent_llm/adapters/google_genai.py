"""Google Gemini (`generateContent` / `streamGenerateContent`) 适配器（接入统一装配与 thoughtSignature 保真）。"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx

from tidaltolabs.agent_llm.adapters.base import (
    BaseChatWireAdapter,
    map_httpx_errors,
    parse_json_object,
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
    unwrap_reasoning_effort,
)
from tidaltolabs.agent_llm.handoff import to_google_genai_contents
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


class GoogleGenAiAdapter(BaseChatWireAdapter):
    """Google Gemini / Vertex `generateContent` 流式与非流式适配器。"""

    def build_endpoint(self, provider: ProviderConfig, model: ModelSpec, *, stream: bool) -> str:
        """构建 Gemini `generateContent` / `streamGenerateContent` 端点 URL。"""
        action = "streamGenerateContent" if stream else "generateContent"
        return default_endpoint_for_path(provider, model, f"/models/{model.model_name}:{action}")

    def build_extra_params(self, provider: ProviderConfig, model: ModelSpec, *, stream: bool) -> dict[str, str]:
        """流式调用时注入 `alt=sse` 查询参数。"""
        del provider, model
        return {"alt": "sse"} if stream else {}

    def build_request_body(
        self,
        ctx: TransformContext,
        prepared_msgs: list[LlmMessage],
        tools: Sequence[dict[str, Any]],
        diagnostics: list[str],
    ) -> dict[str, Any]:
        """将统一消息与推理参数装配为 Google Gemini 请求体。"""
        opts = ctx.options
        sys_inst, contents = to_google_genai_contents(
            prepared_msgs,
            include_thought_parts=True,
            handoff_policy=ctx.handoff_policy,
        )
        gen_cfg: dict[str, Any] = {"maxOutputTokens": effective_max_tokens(ctx)}

        temp = clamp_temperature(opts.temperature, ctx.resolved, ctx.policy, diagnostics)
        if temp is not None:
            gen_cfg["temperature"] = temp
        if opts.top_p is not None:
            gen_cfg["topP"] = opts.top_p
        if opts.top_k is not None:
            gen_cfg["topK"] = int(opts.top_k)
        if opts.stop:
            gen_cfg["stopSequences"] = list(opts.stop)

        if opts.response_format is not None:
            rf = opts.response_format
            if rf.get("type") in ("json_object", "json_schema"):
                gen_cfg["responseMimeType"] = "application/json"
                if rf.get("type") == "json_schema" and isinstance(rf.get("json_schema"), Mapping):
                    schema = rf["json_schema"].get("schema")
                    if isinstance(schema, Mapping):
                        gen_cfg["responseSchema"] = dict(schema)

        thinking_managed = bool(
            opts.enable_thinking is not None
            or opts.thinking_budget_tokens is not None
            or (bool(ctx.resolved.compat.get("uses_thinking_level")) and opts.reasoning_effort)
        )
        if thinking_managed:
            thinking_cfg: dict[str, Any] = {}
            if opts.enable_thinking is False:
                thinking_cfg["includeThoughts"] = False
                thinking_cfg["thinkingBudget"] = 0
            else:
                thinking_cfg["includeThoughts"] = True
                if bool(ctx.resolved.compat.get("uses_thinking_level")) and opts.reasoning_effort:
                    effort_str = unwrap_reasoning_effort(opts.reasoning_effort)
                    if effort_str:
                        thinking_cfg["thinkingLevel"] = effort_str.upper()
                elif opts.thinking_budget_tokens is not None:
                    thinking_cfg["thinkingBudget"] = int(opts.thinking_budget_tokens)
            gen_cfg["thinkingConfig"] = thinking_cfg

        body: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
        if sys_inst is not None:
            body["systemInstruction"] = sys_inst

        if tools:
            decls = []
            for t in tools:
                raw_fn = t.get("function")
                fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else t
                decls.append({
                    "name": fn.get("name"),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                })
            body["tools"] = [{"functionDeclarations": decls}]
            if opts.tool_choice is not None:
                if opts.tool_choice == "auto":
                    body["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
                elif opts.tool_choice == "required":
                    body["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
                elif opts.tool_choice == "none":
                    body["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
                elif isinstance(opts.tool_choice, Mapping):
                    fn_meta = opts.tool_choice.get("function")
                    if isinstance(fn_meta, Mapping) and fn_meta.get("name"):
                        body["toolConfig"] = {
                            "functionCallingConfig": {
                                "mode": "ANY",
                                "allowedFunctionNames": [str(fn_meta["name"])],
                            }
                        }

        merge_extra_params(ctx, body, strip_thinking=thinking_managed, nested_keys=("generationConfig",))
        return body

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
        thought_sigs: dict[str, str] = {}
        thinking_sig: str | None = None
        finish_reason = "stop"
        saw_candidate_finish = False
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
                async for _, payload in iter_sse_events(resp, strict_json=True):
                    raise_for_inline_error(payload, provider.id, model.api)
                    raw_model = payload.get("modelVersion") or payload.get("model")
                    if raw_model:
                        response_model = str(raw_model)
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
            model=response_model,
            api=model.api or "google-genai",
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
