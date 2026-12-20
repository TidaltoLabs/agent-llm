"""4 协议脱敏 VCR 录播回放测试与 M29 非阻断 P2 观察回归测试。"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tidaltolabs.agent_llm import (
    AuthConfig,
    ChatOptions,
    DecisionQuestion,
    LlmContentBlock,
    LlmError,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
    assemble_chat_request,
    to_anthropic_messages,
)
from tidaltolabs.agent_llm.adapters.anthropic_messages import AnthropicMessagesAdapter
from tidaltolabs.agent_llm.adapters.google_genai import GoogleGenAiAdapter
from tidaltolabs.agent_llm.adapters.openai_completions import OpenAiCompletionsAdapter
from tidaltolabs.agent_llm.adapters.openai_responses import OpenAiResponsesAdapter

_VCR_ROOT = Path(__file__).parent / "fixtures" / "vcr"


class _ChunkedSseStream(httpx.AsyncByteStream):
    """按录播分片逐段产出 SSE 字节流，还原真实网络分片接收行为。"""

    def __init__(self, chunks: list[str]) -> None:
        self._chunks = [c.encode("utf-8") for c in chunks]

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for piece in self._chunks:
            yield piece

    async def aclose(self) -> None:
        return None


def _load_vcr_fixture(protocol_dir: str, filename: str) -> dict[str, Any]:
    """读取指定协议目录下的脱敏 VCR JSON 录播夹具。"""
    path = _VCR_ROOT / protocol_dir / filename
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _build_vcr_transport(fixture: dict[str, Any]) -> httpx.MockTransport:
    """根据 VCR 夹具构造 httpx.MockTransport，支持分片 SSE 与 JSON 响应。"""
    resp_spec = fixture["response"]
    status_code = int(resp_spec["status_code"])
    headers = dict(resp_spec.get("headers") or {})
    sse_chunks = resp_spec.get("sse_chunks")

    def _handler(_request: httpx.Request) -> httpx.Response:
        if sse_chunks is not None:
            return httpx.Response(status_code, headers=headers, stream=_ChunkedSseStream(list(sse_chunks)))
        return httpx.Response(status_code, headers=headers, json=resp_spec.get("json_body"))

    return httpx.MockTransport(_handler)


@pytest.mark.asyncio
async def test_vcr_openai_completions_sse_reasoning_and_truncated_tool_call() -> None:
    """回放 OpenAI Chat Completions 多分片 reasoning_content 与 tool_calls 截断夹具。"""
    fixture = _load_vcr_fixture("openai_completions", "sse_reasoning_and_truncated_tool_call.json")
    provider = ProviderConfig.from_preset("openai", api_key="sk-redacted-vcr")
    model = ModelSpec(
        id="oa/vcr-chat",
        provider="openai",
        model_name="gpt-4o",
        kind="chat",
        api="openai-completions",
        compat={"reasoning_extract_mode": "reasoning_content"},
    )
    async with httpx.AsyncClient(transport=_build_vcr_transport(fixture)) as client:
        chunks = [
            c
            async for c in OpenAiCompletionsAdapter().stream(
                client=client,
                provider=provider,
                model=model,
                messages=[LlmMessage.text("user", "查询季度营收报告")],
            )
        ]

    thinking = "".join(c.delta for c in chunks if c.kind == "thinking_delta")
    assert thinking == "先分析用户意图，再决定调用检索工具。"
    done = chunks[-1]
    assert done.kind == "done"
    assert done.finish_reason == "length"
    assert done.normalized_finish_reason == "length"
    assert done.usage is not None
    assert done.usage.prompt_tokens == 120
    assert done.usage.completion_tokens == 256
    assert done.usage is not None
    assert done.usage.reasoning_tokens == 64
    assert len(done.tool_calls) == 1
    assert done.tool_calls[0].id == "call_vcr_trunc_1"
    assert done.tool_calls[0].name == "search_docs"
    assert done.tool_calls[0].raw_arguments == '{"query":"季度营收报告"'
    assert done.tool_calls[0].arguments == {"_raw": '{"query":"季度营收报告"'}


@pytest.mark.asyncio
async def test_vcr_openai_completions_inline_insufficient_quota_non_retryable() -> None:
    """回放 HTTP 200 内联 insufficient_quota 永久性错误，断言 retryable=False。"""
    fixture = _load_vcr_fixture("openai_completions", "inline_insufficient_quota_200.json")
    provider = ProviderConfig.from_preset("openai", api_key="sk-redacted-vcr")
    model = ModelSpec(
        id="oa/vcr-chat",
        provider="openai",
        model_name="gpt-4o",
        kind="chat",
        api="openai-completions",
    )
    async with httpx.AsyncClient(transport=_build_vcr_transport(fixture)) as client:
        with pytest.raises(LlmError) as exc_info:
            await OpenAiCompletionsAdapter().complete(
                client=client,
                provider=provider,
                model=model,
                messages=[LlmMessage.text("user", "hi")],
            )
    assert exc_info.value.error_code == "insufficient_quota"
    assert exc_info.value.status_code == 402
    assert exc_info.value.retryable is False
    assert "quota exhausted" in str(exc_info.value).lower()


@pytest.mark.asyncio
async def test_vcr_openai_completions_429_http_date_retry_after() -> None:
    """回放 HTTP 429 + RFC 7231 HTTP-date Retry-After 响应头。"""
    fixture = _load_vcr_fixture("openai_completions", "rate_limit_429_http_date.json")
    provider = ProviderConfig.from_preset("openai", api_key="sk-redacted-vcr")
    model = ModelSpec(
        id="oa/vcr-chat",
        provider="openai",
        model_name="gpt-4o",
        kind="chat",
        api="openai-completions",
    )
    async with httpx.AsyncClient(transport=_build_vcr_transport(fixture)) as client:
        with pytest.raises(LlmError) as exc_info:
            await OpenAiCompletionsAdapter().complete(
                client=client,
                provider=provider,
                model=model,
                messages=[LlmMessage.text("user", "hi")],
            )
    assert exc_info.value.error_code == "UPSTREAM_HTTP_429"
    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True
    assert exc_info.value.retry_after is not None
    assert exc_info.value.retry_after > 0.0


@pytest.mark.asyncio
async def test_vcr_openai_responses_sse_function_call_delta_complete() -> None:
    """回放 OpenAI Responses 完整正常 SSE：推理摘要、文本与 function_call 参数多分片。"""
    fixture = _load_vcr_fixture("openai_responses", "sse_function_call_delta_complete.json")
    provider = ProviderConfig.from_preset("openai", api_key="sk-redacted-vcr")
    model = ModelSpec(
        id="oa/vcr-resp",
        provider="openai",
        model_name="o3",
        kind="chat",
        api="openai-responses",
    )
    async with httpx.AsyncClient(transport=_build_vcr_transport(fixture)) as client:
        chunks = [
            c
            async for c in OpenAiResponsesAdapter().stream(
                client=client,
                provider=provider,
                model=model,
                messages=[LlmMessage.text("user", "查上海天气")],
            )
        ]

    assert "".join(c.delta for c in chunks if c.kind == "thinking_delta") == "核对参数范围。"
    assert "".join(c.delta for c in chunks if c.kind == "content_delta") == "正在查询天气数据。"
    tool_deltas = [c.delta for c in chunks if c.kind == "tool_call_delta"]
    assert tool_deltas == ['{"city":', '"Shanghai","unit":"c"}']
    done = chunks[-1]
    assert done.kind == "done"
    assert done.normalized_finish_reason == "tool_calls"
    assert done.usage is not None
    assert done.usage.prompt_tokens == 48
    assert done.usage.completion_tokens == 32
    assert done.usage.reasoning_tokens == 10
    assert len(done.tool_calls) == 1
    assert done.tool_calls[0].id == "call_vcr_resp_1"
    assert done.tool_calls[0].name == "get_weather"
    assert done.tool_calls[0].arguments == {"city": "Shanghai", "unit": "c"}


@pytest.mark.asyncio
async def test_vcr_openai_responses_sse_response_failed() -> None:
    """回放 OpenAI Responses response.failed（status=failed）错误事件。"""
    fixture = _load_vcr_fixture("openai_responses", "sse_response_failed.json")
    provider = ProviderConfig.from_preset("openai", api_key="sk-redacted-vcr")
    model = ModelSpec(
        id="oa/vcr-resp",
        provider="openai",
        model_name="o3",
        kind="chat",
        api="openai-responses",
    )
    async with httpx.AsyncClient(transport=_build_vcr_transport(fixture)) as client:
        collected: list[str] = []
        with pytest.raises(LlmError) as exc_info:
            async for ch in OpenAiResponsesAdapter().stream(
                client=client,
                provider=provider,
                model=model,
                messages=[LlmMessage.text("user", "触发失败")],
            ):
                if ch.kind == "content_delta":
                    collected.append(ch.delta)
    assert collected == ["部分输出"]
    assert exc_info.value.error_code == "server_error"
    assert exc_info.value.status_code == 500
    assert exc_info.value.retryable is True
    assert "Upstream generation failed" in str(exc_info.value)


@pytest.mark.asyncio
async def test_vcr_anthropic_multi_thinking_and_redacted_blocks_roundtrip() -> None:
    """回放 Anthropic 多 thinking 块签名分片与 redacted_thinking 块保真重放。"""
    fixture = _load_vcr_fixture("anthropic_messages", "sse_multi_thinking_and_redacted_blocks.json")
    provider = ProviderConfig.from_preset("anthropic", api_key="sk-redacted-vcr")
    model = ModelSpec(
        id="ant/vcr-sonnet",
        provider="anthropic",
        model_name="claude-sonnet-4-5",
        kind="chat",
        api="anthropic-messages",
    )
    async with httpx.AsyncClient(transport=_build_vcr_transport(fixture)) as client:
        chunks = [
            c
            async for c in AnthropicMessagesAdapter().stream(
                client=client,
                provider=provider,
                model=model,
                messages=[LlmMessage.text("user", "多步分析")],
                options=ChatOptions(enable_thinking=True),
            )
        ]

    assert "".join(c.delta for c in chunks if c.kind == "thinking_delta") == "第一段推理。第二段推理。"
    assert "".join(c.delta for c in chunks if c.kind == "content_delta") == "最终结论。"
    done = chunks[-1]
    assert done.kind == "done"
    assert done.normalized_finish_reason == "stop"
    assert done.thinking_signature == "sig_b2_final"
    assert done.usage is not None
    # Anthropic 语义：prompt_tokens = input_tokens(60) + cache_read_input_tokens(12) = 72
    assert done.usage.prompt_tokens == 72
    assert done.usage.completion_tokens == 45
    assert done.usage.cached_tokens == 12
    assert len(done.thinking_blocks) == 3
    assert done.thinking_blocks[0] == LlmContentBlock(
        type="thinking",
        thinking="第一段推理。",
        signature="sig_b0_part1_part2",
    )
    assert done.thinking_blocks[1] == LlmContentBlock(
        type="redacted_thinking",
        data="EncRedactedBlobVCR==",
    )
    assert done.thinking_blocks[2] == LlmContentBlock(
        type="thinking",
        thinking="第二段推理。",
        signature="sig_b2_final",
    )

    # 验证多 thinking 块 + redacted_thinking 块回放至 Anthropic 线格式时签名与顺序完整保真
    replay_msg = LlmMessage(
        role="assistant",
        blocks=(*done.thinking_blocks, LlmContentBlock(type="text", text="最终结论。")),
        metadata={"source_api": "anthropic-messages", "source_model": "claude-sonnet-4-5"},
    )
    _, wire_msgs = to_anthropic_messages(
        [LlmMessage.text("user", "多步分析"), replay_msg, LlmMessage.text("user", "继续")]
    )
    assert wire_msgs[1]["content"] == [
        {"type": "thinking", "thinking": "第一段推理。", "signature": "sig_b0_part1_part2"},
        {"type": "redacted_thinking", "data": "EncRedactedBlobVCR=="},
        {"type": "thinking", "thinking": "第二段推理。", "signature": "sig_b2_final"},
        {"type": "text", "text": "最终结论。"},
    ]


@pytest.mark.asyncio
async def test_vcr_anthropic_sse_error_raw_string_preserved() -> None:
    """回放 Anthropic event: error 且 error 为原始字符串时保留完整原始信息。"""
    fixture = _load_vcr_fixture("anthropic_messages", "sse_error_raw_string.json")
    provider = ProviderConfig.from_preset("anthropic", api_key="sk-redacted-vcr")
    model = ModelSpec(
        id="ant/vcr-sonnet",
        provider="anthropic",
        model_name="claude-sonnet-4-5",
        kind="chat",
        api="anthropic-messages",
    )
    async with httpx.AsyncClient(transport=_build_vcr_transport(fixture)) as client:
        with pytest.raises(LlmError) as exc_info:
            async for _ in AnthropicMessagesAdapter().stream(
                client=client,
                provider=provider,
                model=model,
                messages=[LlmMessage.text("user", "hi")],
            ):
                pass
    assert exc_info.value.error_code == "anthropic_stream_error"
    assert exc_info.value.status_code == 502
    assert exc_info.value.retryable is False
    assert "raw string" in str(exc_info.value)


@pytest.mark.asyncio
async def test_vcr_google_genai_prompt_feedback_blocked() -> None:
    """回放 Google GenAI promptFeedback.blockReason=SAFETY 拦截夹具。"""
    fixture = _load_vcr_fixture("google_genai", "prompt_feedback_blocked.json")
    provider = ProviderConfig.from_preset("google", api_key="redacted-google-key")
    model = ModelSpec(
        id="gg/vcr-pro",
        provider="google",
        model_name="gemini-2.5-pro",
        kind="chat",
        api="google-genai",
    )
    async with httpx.AsyncClient(transport=_build_vcr_transport(fixture)) as client:
        resp = await GoogleGenAiAdapter().complete(
            client=client,
            provider=provider,
            model=model,
            messages=[LlmMessage.text("user", "blocked prompt")],
        )
    assert resp.content == ""
    assert resp.finish_reason == "content_filter"
    assert resp.normalized_finish_reason == "content_filter"
    assert resp.usage.prompt_tokens == 14


@pytest.mark.asyncio
async def test_vcr_google_genai_complete_and_sse_thought_signature() -> None:
    """回放 Google GenAI 非流式与 SSE 流式夹具，验证文本、工具与思考签名保真。"""
    provider = ProviderConfig.from_preset("google", api_key="redacted-google-key")
    model = ModelSpec(
        id="gg/vcr-pro",
        provider="google",
        model_name="gemini-2.5-pro",
        kind="chat",
        api="google-genai",
    )

    fix_sync = _load_vcr_fixture("google_genai", "text_tool_and_thought_signature.json")
    async with httpx.AsyncClient(transport=_build_vcr_transport(fix_sync)) as client:
        resp = await GoogleGenAiAdapter().complete(
            client=client,
            provider=provider,
            model=model,
            messages=[LlmMessage.text("user", "查美元兑人民币汇率")],
        )
    assert resp.thinking == "需要查询实时汇率。"
    assert resp.content == "我来帮你查询汇率。"
    assert resp.thinking_signature == "gsig_think_vcr_01"
    assert resp.thought_signatures == {"call_gg_vcr_1": "gsig_tool_vcr_01"}
    assert resp.tool_calls[0].name == "get_fx_rate"
    assert resp.tool_calls[0].arguments == {"base": "USD", "quote": "CNY"}
    assert resp.usage.reasoning_tokens == 8

    # 回放工具调用 thoughtSignature 至下一轮 assemble_chat_request
    req = assemble_chat_request(
        provider=provider,
        model=model,
        messages=[
            LlmMessage.text("user", "查美元兑人民币汇率"),
            LlmMessage(
                role="assistant",
                blocks=(
                    LlmContentBlock(
                        type="tool_call",
                        call_id="call_gg_vcr_1",
                        name="get_fx_rate",
                        arguments={"base": "USD", "quote": "CNY"},
                    ),
                ),
                metadata={
                    "source_api": "google-genai",
                    "source_model": "gemini-2.5-pro",
                    "thought_signatures": resp.thought_signatures,
                },
            ),
            LlmMessage(
                role="tool",
                blocks=(
                    LlmContentBlock(type="tool_result", call_id="call_gg_vcr_1", name="get_fx_rate", content="7.25"),
                ),
            ),
        ],
    )
    assert req.body["contents"][1]["parts"][0]["thoughtSignature"] == "gsig_tool_vcr_01"

    fix_sse = _load_vcr_fixture("google_genai", "sse_text_tool_and_thought_signature.json")
    async with httpx.AsyncClient(transport=_build_vcr_transport(fix_sse)) as client:
        chunks = [
            c
            async for c in GoogleGenAiAdapter().stream(
                client=client,
                provider=provider,
                model=model,
                messages=[LlmMessage.text("user", "查欧元兑人民币汇率")],
            )
        ]
    assert "".join(c.delta for c in chunks if c.kind == "thinking_delta") == "先分析币种。"
    assert "".join(c.delta for c in chunks if c.kind == "content_delta") == "正在获取最新报价。"
    done = chunks[-1]
    assert done.thinking_signature == "gsig_s_think_1"
    assert done.thought_signatures == {"call_gg_s_1": "gsig_s_tool_1"}
    assert done.tool_calls[0].id == "call_gg_s_1"
    assert done.usage is not None
    assert done.usage.reasoning_tokens == 6


@pytest.mark.asyncio
async def test_p2_openai_responses_dual_orphan_deltas_before_added() -> None:
    """验证 added 前先后收到 call_id 与 item_id 两个孤儿 delta 时不丢参数且按到达顺序拼接。"""
    provider = ProviderConfig.from_preset("openai", api_key="sk-redacted-vcr")
    model = ModelSpec(id="oa/o3", provider="openai", model_name="o3", kind="chat", api="openai-responses")
    adapter = OpenAiResponsesAdapter()

    # 场景 1：先 call_id 再 item_id，然后收到 added + done
    sse_call_first = [
        'data: {"type":"response.function_call_arguments.delta","call_id":"call_o1","delta":"{\\"city\\":"}\n\n',
        'data: {"type":"response.function_call_arguments.delta","item_id":"fc_o1","delta":"\\"Beijing\\"}"}\n\n',
        'data: {"type":"response.output_item.added",'
        '"item":{"id":"fc_o1","type":"function_call","call_id":"call_o1","name":"weather"}}\n\n',
        'data: {"type":"response.output_item.done",'
        '"item":{"id":"fc_o1","type":"function_call","call_id":"call_o1","name":"weather"}}\n\n',
    ]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, stream=_ChunkedSseStream(sse_call_first))
        )
    ) as client:
        chunks = [
            c
            async for c in adapter.stream(
                client=client, provider=provider, model=model, messages=[LlmMessage.text("user", "go")]
            )
        ]
    assert len(chunks[-1].tool_calls) == 1
    assert chunks[-1].tool_calls[0].id == "call_o1"
    assert chunks[-1].tool_calls[0].arguments == {"city": "Beijing"}

    # 场景 2：先 item_id 再 call_id，跳过 added 直接 done
    sse_item_first_done = [
        'data: {"type":"response.function_call_arguments.delta","item_id":"fc_o2","delta":"{\\"k\\":"}\n\n',
        'data: {"type":"response.function_call_arguments.delta","call_id":"call_o2","delta":"42}"}\n\n',
        'data: {"type":"response.output_item.done",'
        '"item":{"id":"fc_o2","type":"function_call","call_id":"call_o2","name":"calc"}}\n\n',
    ]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, stream=_ChunkedSseStream(sse_item_first_done))
        )
    ) as client:
        chunks2 = [
            c
            async for c in adapter.stream(
                client=client, provider=provider, model=model, messages=[LlmMessage.text("user", "go")]
            )
        ]
    assert len(chunks2[-1].tool_calls) == 1
    assert chunks2[-1].tool_calls[0].id == "call_o2"
    assert chunks2[-1].tool_calls[0].arguments == {"k": 42}

    # 场景 3：交替抵达乱序（A1: item_id -> B2: call_id -> A3: item_id -> added -> done）
    sse_interleaved = [
        'data: {"type":"response.function_call_arguments.delta","item_id":"fc_alt","delta":"{\\"a\\":"}\n\n',
        'data: {"type":"response.function_call_arguments.delta","call_id":"call_alt","delta":"1,\\"b\\":"}\n\n',
        'data: {"type":"response.function_call_arguments.delta","item_id":"fc_alt","delta":"2}"}\n\n',
        'data: {"type":"response.output_item.added",'
        '"item":{"id":"fc_alt","type":"function_call","call_id":"call_alt","name":"pair"}}\n\n',
        'data: {"type":"response.output_item.done",'
        '"item":{"id":"fc_alt","type":"function_call","call_id":"call_alt","name":"pair"}}\n\n',
    ]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, stream=_ChunkedSseStream(sse_interleaved))
        )
    ) as client:
        chunks3 = [
            c
            async for c in adapter.stream(
                client=client, provider=provider, model=model, messages=[LlmMessage.text("user", "go")]
            )
        ]
    assert len(chunks3[-1].tool_calls) == 1
    assert chunks3[-1].tool_calls[0].id == "call_alt"
    assert chunks3[-1].tool_calls[0].raw_arguments == '{"a":1,"b":2}'
    assert chunks3[-1].tool_calls[0].arguments == {"a": 1, "b": 2}

    # 场景 4：function_call_arguments.done 已给出权威完整 arguments 时，不与孤儿分片错误拼接
    sse_done_wins = [
        'data: {"type":"response.function_call_arguments.delta","item_id":"fc_dw","delta":"{\\"stale\\":"}\n\n',
        'data: {"type":"response.function_call_arguments.done",'
        '"call_id":"call_dw","name":"final_fn","arguments":"{\\"ok\\":true}"}\n\n',
        'data: {"type":"response.output_item.done",'
        '"item":{"id":"fc_dw","type":"function_call","call_id":"call_dw","name":"final_fn"}}\n\n',
    ]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, stream=_ChunkedSseStream(sse_done_wins))
        )
    ) as client:
        chunks4 = [
            c
            async for c in adapter.stream(
                client=client, provider=provider, model=model, messages=[LlmMessage.text("user", "go")]
            )
        ]
    assert len(chunks4[-1].tool_calls) == 1
    assert chunks4[-1].tool_calls[0].raw_arguments == '{"ok":true}'
    assert chunks4[-1].tool_calls[0].arguments == {"ok": True}


@pytest.mark.asyncio
async def test_p2_router_closed_fast_fail_chat_and_embedding_fallbacks() -> None:
    """验证 aclose() 后 chat.stream / chat.complete / embed 遇到 ROUTER_CLOSED 立即上抛且不遍历 fallback。"""
    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="http://mock.example", auth=AuthConfig(type="none"))},
        models={
            "p/c1": ModelSpec(id="p/c1", provider="p", model_name="m1", kind="chat", api="openai-completions"),
            "p/c2": ModelSpec(id="p/c2", provider="p", model_name="m2", kind="chat", api="openai-completions"),
            "p/e1": ModelSpec(id="p/e1", provider="p", model_name="e1", kind="embedding", api="openai-embeddings"),
            "p/e2": ModelSpec(id="p/e2", provider="p", model_name="e2", kind="embedding", api="openai-embeddings"),
        },
        slots={
            "chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/c1", fallbacks=("p/c2",)),
            "embed.main": SlotBinding(slot="embed.main", kind="embedding", primary="p/e1", fallbacks=("p/e2",)),
        },
    )
    router = LlmRouter(cfg)
    await router.aclose()

    borrow_calls = 0
    orig_borrow = router._borrow_http_client

    @contextlib.asynccontextmanager
    async def _counting_borrow(provider: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
        nonlocal borrow_calls
        borrow_calls += 1
        async with orig_borrow(provider) as client:
            yield client

    router._borrow_http_client = _counting_borrow  # type: ignore[method-assign]

    with pytest.raises(LlmError) as exc_stream:
        async for _ in router.chat("chat.main").stream([LlmMessage.text("user", "hi")]):
            pass
    assert exc_stream.value.error_code == "ROUTER_CLOSED"
    assert borrow_calls == 1

    borrow_calls = 0
    with pytest.raises(LlmError) as exc_complete:
        await router.chat("chat.main").complete([LlmMessage.text("user", "hi")])
    assert exc_complete.value.error_code == "ROUTER_CLOSED"
    assert borrow_calls == 1

    borrow_calls = 0
    with pytest.raises(LlmError) as exc_embed:
        await router.embedding("embed.main").embed(["hello"])
    assert exc_embed.value.error_code == "ROUTER_CLOSED"
    assert borrow_calls == 1


@pytest.mark.asyncio
async def test_p2_router_closed_propagates_in_decision_and_rerank() -> None:
    """验证 aclose() 后 decision / rerank 透传 ROUTER_CLOSED 而非吞为 *_ADAPTER_EXCEPTION。"""
    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="http://mock.example", auth=AuthConfig(type="none"))},
        models={
            "p/dec": ModelSpec(id="p/dec", provider="p", model_name="sys1", kind="decision", api="noop"),
            "p/rr": ModelSpec(id="p/rr", provider="p", model_name="rerank-v3", kind="rerank", api="cohere-rerank"),
        },
        slots={
            "dec.open": SlotBinding(slot="dec.open", kind="decision", primary="p/dec", fail_open=True),
            "dec.strict": SlotBinding(slot="dec.strict", kind="decision", primary="p/dec", fail_open=False),
            "rr.open": SlotBinding(slot="rr.open", kind="rerank", primary="p/rr", fail_open=True),
            "rr.strict": SlotBinding(slot="rr.strict", kind="rerank", primary="p/rr", fail_open=False),
        },
    )
    router = LlmRouter(cfg)
    await router.aclose()

    qs = {"q": DecisionQuestion(type="noul", instructions="ok?")}
    dec_open = await router.decision("dec.open").decide("state", qs)
    assert dec_open.ok is False and dec_open.error_code == "ROUTER_CLOSED"

    with pytest.raises(LlmError) as dec_exc:
        await router.decision("dec.strict").decide("state", qs)
    assert dec_exc.value.error_code == "ROUTER_CLOSED"

    rr_open = await router.rerank("rr.open").rerank("q", ["d1", "d2"])
    assert rr_open.ok is True and rr_open.fallback_used is True and rr_open.error_code == "ROUTER_CLOSED"

    with pytest.raises(LlmError) as rr_exc:
        await router.rerank("rr.strict").rerank("q", ["d1", "d2"])
    assert rr_exc.value.error_code == "ROUTER_CLOSED"


@pytest.mark.asyncio
async def test_p2_router_non_isolated_factory_concurrent_aclose_no_leak() -> None:
    """验证 loop_isolated_clients=False 时，工厂并发 aclose() 不泄漏客户端且新借用报 ROUTER_CLOSED。"""
    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="http://mock.example", auth=AuthConfig(type="none"))},
        models={"p/c": ModelSpec(id="p/c", provider="p", model_name="m", kind="chat", api="openai-completions")},
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/c")},
    )
    entered = asyncio.Event()
    release = asyncio.Event()
    plain_clients: list[httpx.AsyncClient] = []
    acm_clients: list[httpx.AsyncClient] = []
    acm_exits = 0

    def _plain_factory(_provider: ProviderConfig) -> httpx.AsyncClient:
        c = httpx.AsyncClient()
        plain_clients.append(c)
        return c

    router_plain = LlmRouter(
        cfg,
        options=RouterOptions(http_client_factory=_plain_factory, loop_isolated_clients=False),
    )

    async def _use_plain() -> None:
        async with router_plain._borrow_http_client(cfg.providers["p"]):
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=5.0)

    t1 = asyncio.create_task(_use_plain())
    await asyncio.wait_for(entered.wait(), timeout=5.0)
    await router_plain.aclose()
    with pytest.raises(LlmError) as exc1:
        async with router_plain._borrow_http_client(cfg.providers["p"]):
            pass
    assert exc1.value.error_code == "ROUTER_CLOSED"
    release.set()
    await t1
    assert len(plain_clients) == 1 and plain_clients[0].is_closed is True

    entered_acm = asyncio.Event()
    release_acm = asyncio.Event()

    @contextlib.asynccontextmanager
    async def _acm_factory(_provider: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
        nonlocal acm_exits
        async with httpx.AsyncClient() as c:
            acm_clients.append(c)
            yield c
        acm_exits += 1

    router_acm = LlmRouter(cfg, options=RouterOptions(http_client_factory=_acm_factory, loop_isolated_clients=False))

    async def _use_acm() -> None:
        async with router_acm._borrow_http_client(cfg.providers["p"]):
            entered_acm.set()
            await asyncio.wait_for(release_acm.wait(), timeout=5.0)

    t2 = asyncio.create_task(_use_acm())
    await asyncio.wait_for(entered_acm.wait(), timeout=5.0)
    await router_acm.aclose()
    with pytest.raises(LlmError) as exc2:
        async with router_acm._borrow_http_client(cfg.providers["p"]):
            pass
    assert exc2.value.error_code == "ROUTER_CLOSED"
    release_acm.set()
    await t2
    assert len(acm_clients) == 1 and acm_clients[0].is_closed is True
    assert acm_exits == 1


class _DroppingSseStream(httpx.AsyncByteStream):
    """在产出指定分片后模拟底层 TCP 断连 / 协议截断异常。"""

    def __init__(self, chunks: list[str], exc: Exception) -> None:
        self._chunks = [c.encode("utf-8") for c in chunks]
        self._exc = exc

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for piece in self._chunks:
            yield piece
        raise self._exc

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_vcr_quirk_empty_choices_and_duplicate_tool_call_id() -> None:
    """回放空 choices: []（非流式/流式）及重复 tool_call_id / 复用 index 的网关怪癖。"""
    provider = ProviderConfig.from_preset("openai", api_key="sk-redacted-vcr")
    model = ModelSpec(
        id="oa/vcr-quirk",
        provider="openai",
        model_name="gpt-4o",
        kind="chat",
        api="openai-completions",
    )

    fix_sync = _load_vcr_fixture("openai_completions", "empty_choices_200.json")
    async with httpx.AsyncClient(transport=_build_vcr_transport(fix_sync)) as client:
        resp = await OpenAiCompletionsAdapter().complete(
            client=client,
            provider=provider,
            model=model,
            messages=[LlmMessage.text("user", "hi")],
        )
    assert resp.content == ""
    assert resp.tool_calls == ()
    assert resp.finish_reason == "stop"
    assert resp.usage.prompt_tokens == 18

    fix_sse = _load_vcr_fixture("openai_completions", "sse_empty_choices_and_duplicate_tool_call_id.json")
    async with httpx.AsyncClient(transport=_build_vcr_transport(fix_sse)) as client:
        chunks = [
            c
            async for c in OpenAiCompletionsAdapter().stream(
                client=client,
                provider=provider,
                model=model,
                messages=[LlmMessage.text("user", "查询天气和时间")],
            )
        ]
    done = chunks[-1]
    assert done.kind == "done"
    assert done.normalized_finish_reason == "tool_calls"
    assert len(done.tool_calls) == 2
    assert done.tool_calls[0].id == "call_dup_1"
    assert done.tool_calls[0].name == "get_weather"
    assert done.tool_calls[0].arguments == {"city": "Beijing"}
    assert done.tool_calls[1].id == "call_dup_2"
    assert done.tool_calls[1].name == "get_time"
    assert done.tool_calls[1].arguments == {"tz": "Asia/Shanghai"}


@pytest.mark.asyncio
async def test_vcr_quirk_mid_stream_disconnect_and_inline_errors() -> None:
    """回放流中途断连/截断异常与多协议 HTTP 200 内联错误。"""
    p_oa = ProviderConfig.from_preset("openai", api_key="sk-redacted-vcr")
    m_oa = ModelSpec(
        id="oa/vcr-inl",
        provider="openai",
        model_name="gpt-4o",
        kind="chat",
        api="openai-completions",
    )

    # 1. OpenAI Completions SSE 中途内联错误（server_error -> 500, retryable=True）
    fix_oa_err = _load_vcr_fixture("openai_completions", "sse_inline_error_mid_stream.json")
    async with httpx.AsyncClient(transport=_build_vcr_transport(fix_oa_err)) as client:
        seen_oa: list[str] = []
        with pytest.raises(LlmError) as oa_exc:
            async for ch in OpenAiCompletionsAdapter().stream(
                client=client,
                provider=p_oa,
                model=m_oa,
                messages=[LlmMessage.text("user", "go")],
            ):
                if ch.kind == "content_delta":
                    seen_oa.append(ch.delta)
    assert seen_oa == ["开始输出"]
    assert oa_exc.value.error_code == "server_error"
    assert oa_exc.value.status_code == 500
    assert oa_exc.value.retryable is True

    # 2. Google GenAI SSE 未知内联错误码（默认 retryable=False）
    p_gg = ProviderConfig.from_preset("google", api_key="redacted-google-key")
    m_gg = ModelSpec(
        id="gg/vcr-inl",
        provider="google",
        model_name="gemini-2.5-pro",
        kind="chat",
        api="google-genai",
    )
    fix_gg_err = _load_vcr_fixture("google_genai", "sse_inline_error_unknown_code.json")
    async with httpx.AsyncClient(transport=_build_vcr_transport(fix_gg_err)) as client:
        seen_gg: list[str] = []
        with pytest.raises(LlmError) as gg_exc:
            async for ch in GoogleGenAiAdapter().stream(
                client=client,
                provider=p_gg,
                model=m_gg,
                messages=[LlmMessage.text("user", "go")],
            ):
                if ch.kind == "content_delta":
                    seen_gg.append(ch.delta)
    assert seen_gg == ["半截文本"]
    assert gg_exc.value.error_code == "CUSTOM_POLICY_ABORT"
    assert gg_exc.value.retryable is False

    # 3. 流中途 TCP 断连 / RemoteProtocolError 映射为可重试 LLM_NETWORK_ERROR
    mid_drop_chunks = [
        'data: {"id":"chatcmpl-drop","choices":[{"index":0,"delta":{"content":"前半段"}}]}\n\n',
    ]
    transport_drop = httpx.MockTransport(
        lambda _r: httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_DroppingSseStream(mid_drop_chunks, httpx.RemoteProtocolError("peer closed mid-stream")),
        )
    )
    async with httpx.AsyncClient(transport=transport_drop) as client:
        got_before_drop: list[str] = []
        with pytest.raises(LlmError) as drop_exc:
            async for ch in OpenAiCompletionsAdapter().stream(
                client=client,
                provider=p_oa,
                model=m_oa,
                messages=[LlmMessage.text("user", "go")],
            ):
                if ch.kind == "content_delta":
                    got_before_drop.append(ch.delta)
    assert got_before_drop == ["前半段"]
    assert drop_exc.value.error_code == "LLM_NETWORK_ERROR"
    assert drop_exc.value.status_code == 503
    assert drop_exc.value.retryable is True


def test_m34b_pluggable_wire_registry_router_options_and_defensive_copies() -> None:
    """验证 WireApiRegistry 可插拔自定义适配器、RouterOptions、kw_only 与防污染拷贝。"""
    from tidaltolabs.agent_llm import (
        RegistryBundle,
        RouterOptions,
        WireApiRegistry,
    )
    from tidaltolabs.agent_llm.assembly import TransformContext

    class _CustomChatAdapter:
        def build_endpoint(self, provider: ProviderConfig, model: ModelSpec, *, stream: bool) -> str:
            return f"{provider.base_url.rstrip('/')}/custom/{model.model_name}:{'stream' if stream else 'sync'}"

        def build_extra_headers(self, provider: ProviderConfig, model: ModelSpec, *, stream: bool) -> dict[str, str]:
            return {"X-Custom-Wire": "v1"}

        def build_extra_params(self, provider: ProviderConfig, model: ModelSpec, *, stream: bool) -> dict[str, str]:
            return {"mode": "sse" if stream else "json"}

        def build_request_body(
            self,
            ctx: TransformContext,
            prepared_msgs: list[LlmMessage],
            tools: Any,
            diagnostics: list[str],
        ) -> dict[str, Any]:
            return {"custom_model": ctx.model.model_name, "msg_count": len(prepared_msgs)}

        def stream(self, **kwargs: Any) -> Any:
            raise NotImplementedError

        async def complete(self, **kwargs: Any) -> Any:
            raise NotImplementedError

    w_reg = WireApiRegistry()
    w_reg.register_chat("acme-wire", _CustomChatAdapter())
    raw_headers = {"X-Init": "1"}
    provider = ProviderConfig(id="acme", base_url="https://acme.example", default_headers=raw_headers)
    raw_headers["X-Mutated"] = "2"
    assert "X-Mutated" not in provider.default_headers

    raw_compat = {"supports_top_k": False}
    model = ModelSpec(
        id="acme/m1",
        provider="acme",
        model_name="acme-large",
        kind="chat",
        api="acme-wire",
        compat=raw_compat,
    )
    raw_compat["supports_top_k"] = True
    assert model.compat["supports_top_k"] is False

    router = LlmRouter(
        LlmKitConfig(
            providers={"acme": provider},
            models={"acme/m1": model},
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="acme/m1")},
        ),
        options=RouterOptions(wire_registry=w_reg),
    )
    assembled = router.assemble_chat_request("chat.main", [LlmMessage.text("user", "hi")], stream=True)
    assert assembled.url == "https://acme.example/custom/acme-large:stream"
    assert assembled.headers["X-Custom-Wire"] == "v1"
    assert assembled.params["mode"] == "sse"
    assert assembled.body == {"custom_model": "acme-large", "msg_count": 1}

    explanation = router.explain_model("chat.main")
    assert explanation["url"] == "https://acme.example/custom/acme-large:stream"
    assert isinstance(RegistryBundle(), RegistryBundle)

    # 验证大规格 Spec / Options 启用 kw_only=True
    with pytest.raises(TypeError):
        ChatOptions(True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ModelSpec("m", "p", "n", "chat", "openai-completions")  # type: ignore[call-arg]


@pytest.mark.asyncio
async def test_m34b_red_team_fixes_handoff_wire_isolation_pool_and_ping() -> None:
    """红队回归：handoff 跨模/跨协议剥离签名、共享 WireApiRegistry 隔离、pool 异常回收与 ping Fail-Open。"""
    from tidaltolabs.agent_llm import (
        DEFAULT_CAPABILITY_REGISTRY,
        ModelCapability,
        ModelCapabilityRegistry,
        WireApiRegistry,
        prepare_handoff_messages,
    )
    from tidaltolabs.agent_llm.pool import HttpClientPool

    # 1. [P1] prepare_handoff_messages 在未开启 strict_target_replay 时也剥离跨模/跨协议 Google 签名
    src_msg = LlmMessage(
        role="assistant",
        blocks=(
            LlmContentBlock(
                type="tool_call",
                call_id="call_g1",
                name="lookup",
                arguments={"q": "x"},
                signature="gsig_tool_1",
            ),
        ),
        metadata={"thought_signatures": {"call_g1": "gsig_meta_1"}},
    )
    # 跨模型（gemini-2.5-pro -> gemini-2.5-flash）
    h_cross_model = prepare_handoff_messages(
        [src_msg],
        source_model="gemini-2.5-pro",
        target_model="gemini-2.5-flash",
        target_api="google-genai",
    )
    assert h_cross_model[0].blocks[0].signature is None
    assert "thought_signatures" not in h_cross_model[0].metadata

    # 跨协议（-> openai-completions，即使未传 source_model）
    h_cross_api = prepare_handoff_messages(
        [src_msg],
        target_model="gpt-4o",
        target_api="openai-completions",
    )
    assert h_cross_api[0].blocks[0].signature is None
    assert "thought_signatures" not in h_cross_api[0].metadata

    # 2. [P1] 两个 LlmRouter 共享同一外部 WireApiRegistry 但传入不同 capability_registry 时互不串味
    shared_wire = WireApiRegistry()
    cap_a = ModelCapabilityRegistry().with_overrides([
        ModelCapability(match="custom-iso", kind="exact", context_window=11_000, max_output_tokens=1_024)
    ])
    cap_b = ModelCapabilityRegistry().with_overrides([
        ModelCapability(match="custom-iso", kind="exact", context_window=22_000, max_output_tokens=2_048)
    ])
    p_iso = ProviderConfig(id="p", base_url="http://mock.example/v1", auth=AuthConfig(type="none"))
    m_iso = ModelSpec(id="p/m", provider="p", model_name="custom-iso", kind="chat", api="openai-completions")
    cfg_iso = LlmKitConfig(
        providers={"p": p_iso},
        models={"p/m": m_iso},
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
    )
    r_a = LlmRouter(cfg_iso, options=RouterOptions(wire_registry=shared_wire, capability_registry=cap_a))
    r_b = LlmRouter(cfg_iso, options=RouterOptions(wire_registry=shared_wire, capability_registry=cap_b))
    assert shared_wire.get_chat("openai-completions")._capability_registry is DEFAULT_CAPABILITY_REGISTRY  # type: ignore[attr-defined]
    assert r_a.wire_registry.get_chat("openai-completions")._capability_registry is cap_a  # type: ignore[attr-defined]
    assert r_b.wire_registry.get_chat("openai-completions")._capability_registry is cap_b  # type: ignore[attr-defined]
    assert r_a.assemble_chat_request("chat.main", [LlmMessage.text("user", "hi")]).body["max_tokens"] == 1_024
    assert r_b.assemble_chat_request("chat.main", [LlmMessage.text("user", "hi")]).body["max_tokens"] == 2_048

    # 3. [P1] HttpClientPool.borrow 在 lock 块异常时安全关闭 created，避免泄漏
    created_clients: list[httpx.AsyncClient] = []
    calls = {"n": 0}

    def _boom_get_provider(_pid: str) -> ProviderConfig | None:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("boom inside lock")
        return p_iso

    def _plain_fac(_p: ProviderConfig) -> httpx.AsyncClient:
        c = httpx.AsyncClient()
        created_clients.append(c)
        return c

    pool = HttpClientPool(
        get_provider=_boom_get_provider,
        http_client_factory=_plain_fac,
        loop_isolated_clients=True,
    )
    with pytest.raises(RuntimeError, match="boom inside lock"):
        async with pool.borrow(p_iso):
            pass
    assert len(created_clients) == 1 and created_clients[0].is_closed is True

    # 4. [P2] schedule_loop_close 对未运行 loop 直接返回 False（不产生 unawaited coroutine 警告）
    idle_loop = asyncio.new_event_loop()
    try:
        dummy_client = httpx.AsyncClient()
        try:
            assert pool.schedule_loop_close(idle_loop, dummy_client) is False
        finally:
            await dummy_client.aclose()
    finally:
        idle_loop.close()

    # 5. [P2] ChatOptions 深拷贝 tool_choice 与 response_format，防止外部就地污染
    raw_tc: dict[str, Any] = {"type": "function", "function": {"name": "search"}}
    raw_rf: dict[str, Any] = {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}}
    opts = ChatOptions(tool_choice=raw_tc, response_format=raw_rf)
    raw_tc["function"]["name"] = "hijacked"
    raw_rf["json_schema"]["name"] = "hijacked"
    assert isinstance(opts.tool_choice, dict) and opts.tool_choice["function"]["name"] == "search"
    assert isinstance(opts.response_format, dict) and opts.response_format["json_schema"]["name"] == "s"

    # 6. [P2] aclose 后 ping 遵循 Fail-Open 返回 error_code="ROUTER_CLOSED"
    await r_a.aclose()
    ping_res = await r_a.ping("chat.main")
    assert ping_res.ok is False and ping_res.error_code == "ROUTER_CLOSED"

    # 7. [P2] _resolve_target_pair 在 override_slot 场景下同样校验 expected_kind
    m_emb = ModelSpec(id="p/e", provider="p", model_name="emb-1", kind="embedding", api="openai-embeddings")
    r_kind = LlmRouter(
        LlmKitConfig(
            providers={"p": p_iso},
            models={"p/m": m_iso, "p/e": m_emb},
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
        )
    )
    # 模拟绕过 override_slot 直接写入跨 kind 覆盖，确保 _resolve_target_pair 严格拦截
    token = r_kind._slot_overrides.set({"chat.main": "p/e"})
    try:
        from tidaltolabs.agent_llm import ModelNotFoundError

        with pytest.raises(ModelNotFoundError):
            r_kind._resolve_target_pair("chat.main", is_slot=True)
    finally:
        r_kind._slot_overrides.reset(token)

    # 8. [P1] borrow() 在 discard_created 异步回收点被取消时，不泄漏现有客户端 _inflight_counts
    cancel_pool = HttpClientPool(
        get_provider=lambda _pid: p_iso,
        http_client_factory=lambda _p: httpx.AsyncClient(),
        loop_isolated_clients=True,
    )
    entered_discard = asyncio.Event()

    async def _blocking_safe_aclose(_c: httpx.AsyncClient) -> None:
        entered_discard.set()
        await asyncio.sleep(10)

    orig_safe_aclose = cancel_pool.safe_aclose_client

    async with cancel_pool.borrow(p_iso) as first_client:
        cancel_pool.safe_aclose_client = _blocking_safe_aclose  # type: ignore[method-assign,assignment]
        cid = id(first_client)
        assert cancel_pool._inflight_counts.get(cid, 0) == 1

        async def _concurrent_borrow() -> None:
            async with cancel_pool.borrow(p_iso):
                pass

        orig_create = cancel_pool._create_provider_http_client
        loop = asyncio.get_running_loop()
        loop_pool = cancel_pool._loop_clients[loop]
        del loop_pool[p_iso.id]

        created_discard: list[httpx.AsyncClient] = []

        async def _race_create(p: ProviderConfig) -> httpx.AsyncClient:
            new_c = await orig_create(p)
            created_discard.append(new_c)
            loop_pool[p_iso.id] = first_client
            return new_c

        cancel_pool._create_provider_http_client = _race_create  # type: ignore[method-assign,assignment]
        task = asyncio.create_task(_concurrent_borrow())
        await asyncio.wait_for(entered_discard.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # 无论 discard_created 回收点是否被取消，first_client 引用计数都必须准确回落为 1
        assert cancel_pool._inflight_counts.get(cid, 0) == 1
        cancel_pool._create_provider_http_client = orig_create  # type: ignore[method-assign]
        cancel_pool.safe_aclose_client = orig_safe_aclose  # type: ignore[method-assign]
        for dc in created_discard:
            await dc.aclose()
    assert cancel_pool._inflight_counts.get(cid, 0) == 0
    await cancel_pool.aclose()
