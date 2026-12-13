"""Google Gemini (`generateContent` / `streamGenerateContent`) 适配器。"""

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


class GoogleGenAiAdapter:
    """Google Gemini / Vertex `generateContent` 流式与非流式适配器。"""

    def _endpoint(self, provider: ProviderConfig, model: ModelSpec, *, stream: bool) -> str:
        action = "streamGenerateContent" if stream else "generateContent"
        return f"{provider.base_url}/models/{model.model_name}:{action}"

    def _build_body(
        self,
        model: ModelSpec,
        messages: Sequence[LlmMessage | Any],
        tools: Sequence[dict[str, Any]],
        options: ChatOptions | None,
    ) -> dict[str, Any]:
        opts = options or ChatOptions()
        sys_inst, contents = to_google_genai_contents(messages)
        gen_cfg: dict[str, Any] = {"maxOutputTokens": opts.max_tokens or model.max_output_tokens}
        if opts.temperature is not None:
            gen_cfg["temperature"] = opts.temperature
        if opts.top_p is not None:
            gen_cfg["topP"] = opts.top_p
        if opts.enable_thinking is not None or opts.thinking_budget_tokens is not None:
            thinking_cfg: dict[str, Any] = {}
            if opts.enable_thinking is False:
                thinking_cfg["includeThoughts"] = False
                thinking_cfg["thinkingBudget"] = 0
            else:
                thinking_cfg["includeThoughts"] = True
                if opts.thinking_budget_tokens is not None:
                    thinking_cfg["thinkingBudget"] = int(opts.thinking_budget_tokens)
            gen_cfg["thinkingConfig"] = thinking_cfg

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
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
        url = self._endpoint(provider, model, stream=True)
        headers = build_request_headers(provider)
        params = {**provider.auth.build_query_params(), "alt": "sse"}
        body = self._build_body(model, messages, tools, options)
        usage = TokenUsage()
        tool_calls: list[ToolCall] = []
        finish_reason = "stop"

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
                        if "text" in part and part["text"]:
                            if part.get("thought"):
                                yield ChatStreamChunk(kind="thinking_delta", delta=str(part["text"]))
                            else:
                                yield ChatStreamChunk(kind="content_delta", delta=str(part["text"]))
                        elif "functionCall" in part:
                            fc = part["functionCall"]
                            args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                            tool_calls.append(
                                ToolCall(
                                    id=f"call_{len(tool_calls)}",
                                    name=str(fc.get("name") or ""),
                                    arguments=args,
                                    raw_arguments=json.dumps(args, ensure_ascii=False),
                                )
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
        url = self._endpoint(provider, model, stream=False)
        headers = build_request_headers(provider)
        params = provider.auth.build_query_params()
        body = self._build_body(model, messages, tools, options)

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

        candidates = data.get("candidates") or []
        cand = candidates[0] if candidates else {}
        texts: list[str] = []
        thinkings: list[str] = []
        tcs: list[ToolCall] = []
        for part in (cand.get("content") or {}).get("parts") or ():
            if "text" in part:
                if part.get("thought"):
                    thinkings.append(str(part["text"] or ""))
                else:
                    texts.append(str(part["text"] or ""))
            elif "functionCall" in part:
                fc = part["functionCall"]
                args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                tcs.append(
                    ToolCall(
                        id=f"call_{len(tcs)}",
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
        )
