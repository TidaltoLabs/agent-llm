"""OpenAI Chat Completions 协议适配器（兼容 OpenAI / vLLM / DeepSeek / Ollama / 百炼等）。"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal

import httpx

from tidaltolabs.agent_llm.adapters.base import build_request_headers, raise_for_http_error
from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.handoff import to_openai_completions_messages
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
    """标准 `/chat/completions` 适配器，吸收 thinking 控制与推理流字段差异。"""

    def _endpoint(self, provider: ProviderConfig, model: ModelSpec) -> str:
        path = str(model.compat.get("endpoint_path") or "/chat/completions")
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
        body: dict[str, Any] = {
            "model": model.model_name,
            "messages": to_openai_completions_messages(messages),
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}

        max_tokens = opts.max_tokens or model.max_output_tokens
        max_field = str(model.compat.get("max_tokens_field") or "max_tokens")
        body[max_field] = max_tokens

        if opts.temperature is not None:
            body["temperature"] = opts.temperature
        if opts.top_p is not None:
            body["top_p"] = opts.top_p
        if opts.presence_penalty is not None:
            body["presence_penalty"] = opts.presence_penalty
        if opts.response_format is not None:
            body["response_format"] = opts.response_format
        if tools:
            body["tools"] = list(tools)
            if opts.tool_choice is not None:
                body["tool_choice"] = opts.tool_choice

        # 按 compat.thinking_control 注入各家思维链参数
        thinking_ctrl = str(model.compat.get("thinking_control") or "none")
        if thinking_ctrl == "qwen_vllm":
            eff_thinking = True if opts.enable_thinking is None else bool(opts.enable_thinking)
            template_kwargs: dict[str, Any] = {"enable_thinking": eff_thinking}
            if eff_thinking:
                if opts.preserve_thinking is not None:
                    template_kwargs["preserve_thinking"] = opts.preserve_thinking
                if opts.reasoning_effort:
                    body["reasoning_effort"] = opts.reasoning_effort
            body["chat_template_kwargs"] = template_kwargs
            if opts.top_k is not None:
                body["top_k"] = opts.top_k
        elif thinking_ctrl == "openai_effort" and opts.reasoning_effort:
            body["reasoning_effort"] = opts.reasoning_effort

        if opts.extra_params:
            body.update(opts.extra_params)
        return body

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
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached,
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
        headers = build_request_headers(provider)
        params = provider.auth.build_query_params()
        body = self._build_body(model, messages, tools, options, stream=True)

        think_parser = ThinkTagStreamParser()
        tc_acc = ToolCallAccumulator()
        usage = TokenUsage()
        finish_reason = "stop"
        extract_mode = str(model.compat.get("reasoning_extract") or "auto")

        try:
            async with client.stream(
                "POST",
                url,
                headers=headers,
                params=params,
                json=body,
                timeout=provider.timeout_ms / 1000.0,
            ) as resp:
                raise_for_http_error(resp, provider.id, model.api)
                async for _, payload in iter_sse_events(resp):
                    if payload.get("_done"):
                        break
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
                        r_delta = delta.get("reasoning_content") or delta.get("reasoning")
                        if isinstance(r_delta, str) and r_delta:
                            yield ChatStreamChunk(kind="thinking_delta", delta=r_delta)

                    c_delta = delta.get("content")
                    if isinstance(c_delta, str) and c_delta:
                        if extract_mode in ("auto", "think_tag"):
                            for kind, piece in think_parser.feed(c_delta):
                                ev_kind: Literal["thinking_delta", "content_delta"] = (
                                    "thinking_delta" if kind == "thinking" else "content_delta"
                                )
                                yield ChatStreamChunk(kind=ev_kind, delta=piece)
                        else:
                            yield ChatStreamChunk(kind="content_delta", delta=c_delta)

                    if isinstance(delta.get("tool_calls"), list):
                        tc_acc.feed_delta(delta["tool_calls"])
        except httpx.TimeoutException as exc:
            raise LlmError("LLM_TIMEOUT", f"请求 {model.id} 超时", status_code=504, retryable=True) from exc
        except httpx.RequestError as exc:
            raise LlmError(
                "LLM_NETWORK_ERROR",
                f"连接 {provider.id} 失败: {exc}",
                status_code=503,
                retryable=True,
            ) from exc

        for kind, piece in think_parser.flush():
            flush_kind: Literal["thinking_delta", "content_delta"] = (
                "thinking_delta" if kind == "thinking" else "content_delta"
            )
            yield ChatStreamChunk(kind=flush_kind, delta=piece)

        yield ChatStreamChunk(
            kind="done",
            tool_calls=tc_acc.build(),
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
        headers = build_request_headers(provider)
        params = provider.auth.build_query_params()
        body = self._build_body(model, messages, tools, options, stream=False)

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

        choices = data.get("choices") or []
        first = choices[0] if choices else {}
        msg = first.get("message") or {}
        raw_content = str(msg.get("content") or "")
        raw_reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        tag_thinking, clean_content = split_think_content(raw_content)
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

        return ChatResponse(
            content=clean_content,
            thinking=thinking,
            tool_calls=tuple(parsed_calls),
            finish_reason=str(first.get("finish_reason") or "stop"),
            model=str(data.get("model") or model.model_name),
            usage=self._extract_usage(data.get("usage")),
            latency_ms=int((time.monotonic() - started) * 1000),
        )
