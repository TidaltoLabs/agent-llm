"""四大 Chat Wire API 适配器离线单测（httpx.MockTransport）。"""

from __future__ import annotations

import json

import httpx
import pytest

from tidaltolabs.agent_llm import (
    AuthConfig,
    ChatOptions,
    LlmError,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
)


async def test_openai_completions_stream_complete_and_think_tags() -> None:
    """验证 openai-completions 流式与非流式（thinking、tool_calls、cached_tokens 与 <think> 标签）。"""
    captured_body: dict[str, object] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal captured_body
        captured_body = json.loads(req.content.decode("utf-8"))
        if not captured_body.get("stream"):
            return httpx.Response(
                200,
                json={
                    "model": "qwen3.8",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "<think>内部思考</think>非流结论",
                                "tool_calls": [
                                    {"id": "c1", "function": {"name": "calc", "arguments": '{"n": 2}'}}
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                },
            )
        sse = (
            'data: {"choices":[{"delta":{"reasoning_content":"深度分析"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"答案如下"}}]}\n\n'
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1",'
            '"function":{"name":"run","arguments":"{\\"k\\":1}"}}]}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],'
            '"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,'
            '"prompt_tokens_details":{"cached_tokens":75}}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    cfg = LlmKitConfig(
        providers={
            "p": ProviderConfig(
                id="p",
                base_url="https://vllm.local/v1",
                auth=AuthConfig(type="bearer", token="t"),
            )
        },
        models={
            "p/qwen": ModelSpec(
                id="p/qwen",
                provider="p",
                model_name="qwen3.8",
                kind="chat",
                api="openai-completions",
                compat={"thinking_control": "qwen_chat_template", "reasoning_extract": "auto"},
            )
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/qwen")},
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))

    events = [
        ch
        async for ch in router.chat("chat.main").stream(
            [LlmMessage.text("user", "hi")],
            tools=[{"type": "function", "function": {"name": "run", "parameters": {}}}],
            options=ChatOptions(
                enable_thinking=True,
                preserve_thinking=True,
                reasoning_effort="xhigh",
                top_k=20,
            ),
        )
    ]

    assert captured_body["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True}
    assert captured_body["reasoning_effort"] == "xhigh"
    assert events[0].kind == "thinking_delta" and events[0].delta == "深度分析"
    assert events[1].kind == "content_delta" and events[1].delta == "答案如下"
    done = events[-1]
    assert done.kind == "done" and done.tool_calls[0].name == "run"
    assert done.usage is not None and done.usage.cached_tokens == 75 and done.usage.cache_hit_pct == 75.0

    comp = await router.chat("chat.main").complete([LlmMessage.text("user", "hi")])
    assert comp.thinking == "内部思考" and comp.content == "非流结论"
    assert comp.tool_calls[0].arguments == {"n": 2}
    await client.aclose()


async def test_openai_responses_anthropic_and_gemini_adapters() -> None:
    """验证 openai-responses、anthropic-messages 与 google-genai 三个协议适配器的全链路。"""
    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/responses"):
            body = json.loads(req.content.decode("utf-8"))
            if body.get("stream"):
                sse = (
                    'event: response.reasoning_summary_text.delta\n'
                    'data: {"type":"response.reasoning_summary_text.delta","delta":"想一下"}\n\n'
                    'event: response.output_text.delta\n'
                    'data: {"type":"response.output_text.delta","delta":"Resp文本"}\n\n'
                    'event: response.output_item.done\n'
                    'data: {"type":"response.output_item.done","item":{"type":"function_call",'
                    '"call_id":"fc_1","name":"lookup","arguments":"{\\"id\\":1}"}}\n\n'
                    'event: response.completed\n'
                    'data: {"type":"response.completed","response":{"usage":{"input_tokens":10,'
                    '"output_tokens":5,"total_tokens":15}}}\n\n'
                )
                return httpx.Response(200, text=sse)
            return httpx.Response(
                200,
                json={
                    "output": [
                        {"type": "message", "content": [{"type": "output_text", "text": "Resp完整"}]},
                        {"type": "function_call", "call_id": "fc_2", "name": "ping", "arguments": "{}"},
                    ]
                },
            )
        if path.endswith("/v1/messages"):
            body = json.loads(req.content.decode("utf-8"))
            if body.get("stream"):
                sse = (
                    'event: message_start\n'
                    'data: {"message":{"usage":{"input_tokens":20,"cache_read_input_tokens":10}}}\n\n'
                    'event: content_block_start\n'
                    'data: {"index":1,"content_block":{"type":"tool_use","id":"tu_1","name":"find"}}\n\n'
                    'event: content_block_delta\n'
                    'data: {"index":0,"delta":{"type":"thinking_delta","thinking":"Claude思考"}}\n\n'
                    'event: content_block_delta\n'
                    'data: {"index":0,"delta":{"type":"text_delta","text":"Claude流"}}\n\n'
                    'event: content_block_delta\n'
                    'data: {"index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\": 9}"}}\n\n'
                    'event: content_block_stop\ndata: {"index":1}\n\n'
                    'event: message_delta\n'
                    'data: {"delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":8}}\n\n'
                )
                return httpx.Response(200, text=sse)
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "c-think"},
                        {"type": "text", "text": "Claude非流"},
                        {"type": "tool_use", "id": "tu_2", "name": "toolA", "input": {"k": "v"}},
                    ],
                    "usage": {"input_tokens": 12, "output_tokens": 4},
                },
            )
        if ":streamGenerateContent" in path:
            sse = (
                'data: {"candidates":[{"content":{"parts":[{"text":"Gemini流"},'
                '{"functionCall":{"name":"g_fn","args":{"a":1}}}]},"finishReason":"STOP"}],'
                '"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":4,"totalTokenCount":9}}\n\n'
            )
            return httpx.Response(200, text=sse)
        if ":generateContent" in path:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "Gemini回复"},
                                    {"functionCall": {"name": "g_tool", "args": {"z": 3}}},
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3, "totalTokenCount": 10},
                },
            )
        return httpx.Response(404)

    cfg = LlmKitConfig(
        providers={
            "oai": ProviderConfig(id="oai", base_url="https://api.openai.com/v1"),
            "ant": ProviderConfig(
                id="ant",
                base_url="https://api.anthropic.com",
                auth=AuthConfig(type="header", header_name="x-api-key", token="ak"),
            ),
            "gem": ProviderConfig(
                id="gem",
                base_url="https://generativelanguage.googleapis.com/v1beta",
                auth=AuthConfig(type="query", token="gk"),
            ),
        },
        models={
            "oai/resp": ModelSpec(
                id="oai/resp",
                provider="oai",
                model_name="gpt-5",
                kind="chat",
                api="openai-responses",
            ),
            "ant/claude": ModelSpec(
                id="ant/claude",
                provider="ant",
                model_name="claude-4",
                kind="chat",
                api="anthropic-messages",
                compat={"cache_strategy": "anthropic_cache_control"},
            ),
            "gem/gemini": ModelSpec(
                id="gem/gemini",
                provider="gem",
                model_name="gemini-2.5",
                kind="chat",
                api="google-genai",
            ),
        },
        slots={
            "chat.resp": SlotBinding(slot="chat.resp", kind="chat", primary="oai/resp"),
            "chat.ant": SlotBinding(slot="chat.ant", kind="chat", primary="ant/claude"),
            "chat.gem": SlotBinding(slot="chat.gem", kind="chat", primary="gem/gemini"),
        },
    )
    tool_def = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))

    r1 = await router.chat("chat.resp").complete([LlmMessage.text("user", "hi")], tools=tool_def)
    assert r1.content == "Resp完整" and r1.tool_calls[0].name == "ping"
    s1 = [c async for c in router.chat("chat.resp").stream([LlmMessage.text("user", "hi")], tools=tool_def)]
    assert s1[1].delta == "Resp文本" and s1[-1].tool_calls[0].name == "lookup"

    r2 = await router.chat("chat.ant").complete(
        [LlmMessage.text("user", "hi")],
        tools=tool_def,
        options=ChatOptions(enable_thinking=True),
    )
    assert r2.content == "Claude非流" and r2.thinking == "c-think" and r2.tool_calls[0].name == "toolA"
    s2 = [c async for c in router.chat("chat.ant").stream([LlmMessage.text("user", "hi")], tools=tool_def)]
    assert s2[0].delta == "Claude思考"
    assert s2[-1].tool_calls[0].arguments == {"x": 9}
    assert s2[-1].usage is not None and s2[-1].usage.cached_tokens == 10

    r3 = await router.chat("chat.gem").complete([LlmMessage.text("user", "hi")], tools=tool_def)
    assert r3.content == "Gemini回复" and r3.tool_calls[0].name == "g_tool"
    s3 = [c async for c in router.chat("chat.gem").stream([LlmMessage.text("user", "hi")], tools=tool_def)]
    assert s3[0].delta == "Gemini流" and s3[-1].tool_calls[0].name == "g_fn"
    await client.aclose()


async def test_http_timeout_raises_llm_error() -> None:
    """上游超时应抛出可重试的 LlmError(LLM_TIMEOUT)。"""
    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=req)

    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="https://api.local/v1")},
        models={"p/m": ModelSpec(id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions")},
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))
    with pytest.raises(LlmError) as exc:
        await router.chat("chat.main").complete([LlmMessage.text("user", "hi")])
    assert exc.value.error_code == "LLM_TIMEOUT" and exc.value.retryable is True
    await client.aclose()


async def test_openai_completions_prompt_cache_hit_tokens_and_clamping() -> None:
    """验证 OpenAiCompletionsAdapter 支持 prompt_cache_hit_tokens 并钳位缓存命中不超总提示词数。"""
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen3.8",
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "prompt_cache_hit_tokens": 180,
                },
            },
        )

    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="https://api.local/v1")},
        models={"p/m": ModelSpec(id="p/m", provider="p", model_name="qwen3.8", kind="chat", api="openai-completions")},
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))
    resp = await router.chat("chat.main").complete([LlmMessage.text("user", "hi")])
    assert resp.usage.prompt_tokens == 100
    assert resp.usage.total_tokens == 105
    assert resp.usage.cached_tokens == 100
    await client.aclose()


@pytest.mark.parametrize(
    ("api", "req_model", "real_model", "sse_with_model", "sse_without_model"),
    [
        (
            "openai-completions",
            "alias-chat",
            "gpt-4o-2024-11-20",
            (
                'data: {"model":"gpt-4o-2024-11-20","choices":[{"delta":{"content":"hi"}}]}\n\n'
                'data: {"model":"gpt-4o-2024-11-20","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ),
            (
                'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ),
        ),
        (
            "openai-responses",
            "alias-resp",
            "gpt-4.1-2025-04-14",
            (
                'event: response.created\n'
                'data: {"type":"response.created","response":{"id":"r1","model":"gpt-4.1-2025-04-14"}}\n\n'
                'event: response.output_text.delta\n'
                'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
                'event: response.completed\n'
                'data: {"type":"response.completed",'
                '"response":{"id":"r1","model":"gpt-4.1-2025-04-14","status":"completed"}}\n\n'
            ),
            (
                'event: response.output_text.delta\n'
                'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
                'event: response.completed\n'
                'data: {"type":"response.completed","response":{"id":"r1","status":"completed"}}\n\n'
            ),
        ),
        (
            "anthropic-messages",
            "alias-claude",
            "claude-sonnet-4-20250514",
            (
                'event: message_start\n'
                'data: {"type":"message_start",'
                '"message":{"model":"claude-sonnet-4-20250514","usage":{"input_tokens":5,"output_tokens":0}}}\n\n'
                'event: content_block_delta\n'
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n'
                'event: message_delta\n'
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n'
            ),
            (
                'event: message_start\n'
                'data: {"type":"message_start","message":{"usage":{"input_tokens":5,"output_tokens":0}}}\n\n'
                'event: content_block_delta\n'
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n'
                'event: message_delta\n'
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n'
            ),
        ),
        (
            "google-genai",
            "alias-gemini",
            "gemini-2.5-pro-001",
            (
                'data: {"candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP"}],'
                '"modelVersion":"gemini-2.5-pro-001"}\n\n'
            ),
            (
                'data: {"candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP"}]}\n\n'
            ),
        ),
    ],
)
async def test_four_adapters_stream_done_model_and_api_passthrough(
    api: str,
    req_model: str,
    real_model: str,
    sse_with_model: str,
    sse_without_model: str,
) -> None:
    """验证 4 家 Chat Adapter 流式 done chunk 透传响应真实 model 与对应 api，缺失时回退请求 model_name。"""
    call_count = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        sse = sse_with_model if call_count == 1 else sse_without_model
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    cfg = LlmKitConfig(
        providers={
            "p": ProviderConfig(
                id="p",
                base_url="https://api.local/v1",
                auth=AuthConfig(type="bearer", token="k"),
            )
        },
        models={"p/m": ModelSpec(id="p/m", provider="p", model_name=req_model, kind="chat", api=api)},
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))

    chunks_with = [c async for c in router.chat("chat.main").stream([LlmMessage.text("user", "hi")])]
    assert chunks_with[-1].kind == "done"
    assert chunks_with[-1].model == real_model
    assert chunks_with[-1].api == api

    chunks_without = [c async for c in router.chat("chat.main").stream([LlmMessage.text("user", "hi")])]
    assert chunks_without[-1].kind == "done"
    assert chunks_without[-1].model == req_model
    assert chunks_without[-1].api == api
    await client.aclose()


async def test_resolve_azure_api_version_shared_between_assembly_and_ping() -> None:
    """验证 Azure api-version 统一解析函数优先级及 assembly 与 _ping_pair 行为一致性。"""
    from tidaltolabs.agent_llm import assemble_chat_request
    from tidaltolabs.agent_llm.presets import (
        DEFAULT_AZURE_API_VERSION,
        ProviderPreset,
        resolve_azure_api_version,
    )

    p_plain = ProviderConfig(id="az", base_url="https://demo.openai.azure.com", preset="azure")
    p_explicit = ProviderConfig(
        id="az",
        base_url="https://demo.openai.azure.com",
        preset="azure",
        extra_options={"api_version": "2025-02-01-preview"},
    )
    preset_custom = ProviderPreset(id="azure", display_name="Azure", api_version_default="2024-12-01")
    preset_empty = ProviderPreset(id="azure", display_name="Azure", api_version_default=None)

    assert resolve_azure_api_version(p_plain, None) == DEFAULT_AZURE_API_VERSION
    assert resolve_azure_api_version(p_plain, preset_empty) == DEFAULT_AZURE_API_VERSION
    assert resolve_azure_api_version(p_plain, preset_custom) == "2024-12-01"
    assert resolve_azure_api_version(p_explicit, preset_custom) == "2025-02-01-preview"

    captured_ping_params: dict[str, str] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured_ping_params.update(dict(req.url.params))
        return httpx.Response(200, json={"data": [{"id": "gpt-4o"}]})

    for provider, expected in (
        (p_plain, DEFAULT_AZURE_API_VERSION),
        (p_explicit, "2025-02-01-preview"),
    ):
        captured_ping_params.clear()
        model = ModelSpec(id="az/gpt4o", provider="az", model_name="gpt-4o", kind="chat", api="openai-completions")
        assembled = assemble_chat_request(
            provider=provider,
            model=model,
            messages=[LlmMessage.text("user", "hi")],
        )
        assert assembled.params["api-version"] == expected

        cfg = LlmKitConfig(
            providers={"az": provider},
            models={"az/gpt4o": model},
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="az/gpt4o")},
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        router = LlmRouter(cfg, options=RouterOptions(http_client=client))
        res = await router._ping_pair(provider, model)
        assert res.ok is True
        assert captured_ping_params["api-version"] == expected
        await client.aclose()
