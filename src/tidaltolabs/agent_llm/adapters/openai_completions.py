"""OpenAI Chat Completions 协议适配器（兼容 OpenAI / vLLM / DeepSeek / Ollama / 百炼等）。"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal

import httpx

from tidaltolabs.agent_llm.adapters.base import (
    build_request_headers,
    raise_for_http_error,
    raise_for_http_error_async,
)
from tidaltolabs.agent_llm.capabilities import (
    DEFAULT_CAPABILITY_REGISTRY,
    ModelCapabilityRegistry,
    ResolvedCapability,
    strip_thinking_keys,
)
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
    """标准 `/chat/completions` 适配器，吸收 thinking 控制、能力表自动推导与推理流字段差异。"""

    def __init__(self, *, capability_registry: ModelCapabilityRegistry | None = None) -> None:
        self._capability_registry = capability_registry or DEFAULT_CAPABILITY_REGISTRY

    def _resolve_capability(self, model: ModelSpec) -> ResolvedCapability:
        return self._capability_registry.resolve(model.model_name)

    @staticmethod
    def _extract_reasoning_text(obj: dict[str, Any], field_mode: str) -> str:
        if field_mode == "reasoning_content":
            val = obj.get("reasoning_content")
            return val if isinstance(val, str) else ""
        if field_mode == "reasoning":
            val = obj.get("reasoning")
            return val if isinstance(val, str) else ""
        if field_mode == "both":
            val = obj.get("reasoning_content") or obj.get("reasoning")
            return val if isinstance(val, str) else ""
        return ""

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

        # 按 compat.thinking_control 或能力表自动推导各家思维链参数
        raw_ctrl = model.compat.get("thinking_control")
        resolved = self._resolve_capability(model)
        eff_ctrl = str(raw_ctrl) if raw_ctrl not in (None, "", "auto") else resolved.thinking_toggle
        thinking_managed = False

        if raw_ctrl == "qwen_vllm" or (eff_ctrl == "qwen_chat_template" and opts.enable_thinking is not None):
            eff_thinking = True if opts.enable_thinking is None else bool(opts.enable_thinking)
            template_kwargs: dict[str, Any] = {"enable_thinking": eff_thinking}
            if eff_thinking:
                if opts.preserve_thinking is not None:
                    template_kwargs["preserve_thinking"] = opts.preserve_thinking
                if opts.reasoning_effort:
                    body["reasoning_effort"] = opts.reasoning_effort
            body["chat_template_kwargs"] = template_kwargs
            thinking_managed = True
        elif eff_ctrl == "deepseek_thinking" and opts.enable_thinking is not None:
            body["thinking"] = {"type": "enabled" if opts.enable_thinking else "disabled"}
            thinking_managed = True
        elif eff_ctrl == "openai_effort" and opts.reasoning_effort:
            body["reasoning_effort"] = opts.reasoning_effort

        if opts.top_k is not None:
            body["top_k"] = opts.top_k

        if opts.extra_params:
            extra = dict(opts.extra_params)
            if thinking_managed and bool(model.compat.get("strip_conflicting_thinking_keys", True)):
                extra = strip_thinking_keys(extra, source=f"model:{model.id}")
            body.update(extra)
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
        resolved_cap = self._resolve_capability(model)
        eff_reasoning_field = (
            resolved_cap.reasoning_field if extract_mode == "auto" else extract_mode
        )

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
                        r_delta = self._extract_reasoning_text(delta, eff_reasoning_field)
                        if r_delta:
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

        choices = data.get("choices") or []
        first = choices[0] if choices else {}
        msg = first.get("message") or {}
        raw_content = str(msg.get("content") or "")
        extract_mode = str(model.compat.get("reasoning_extract") or "auto")
        resolved_cap = self._resolve_capability(model)
        eff_reasoning_field = (
            resolved_cap.reasoning_field if extract_mode == "auto" else extract_mode
        )
        raw_reasoning = (
            "" if extract_mode == "none" else self._extract_reasoning_text(msg, eff_reasoning_field)
        )
        if extract_mode in ("auto", "think_tag"):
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

        compat_fallback = model.compat.get("reasoning_fallback_into_content")
        allow_fallback = (
            bool(compat_fallback)
            if compat_fallback is not None
            else resolved_cap.reasoning_fallback_into_content
        )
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
        )
