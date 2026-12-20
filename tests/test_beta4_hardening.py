"""M06 agent-llm v1.0.0-beta.4 实证缺陷回归测试。"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from tidaltolabs.agent_llm import (
    ChatOptions,
    ChatResponse,
    DecisionQuestion,
    JudgmentInput,
    JudgmentSpec,
    LlmError,
    LlmKitConfig,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RetryPolicy,
    RouterOptions,
    SlotBinding,
    ToolCallAccumulator,
    assemble_chat_request,
    coerce_llm_message,
    run_judgment,
)
from tidaltolabs.agent_llm.adapters.chat_decision import ChatStructuredDecisionAdapter
from tidaltolabs.agent_llm.adapters.openai_completions import OpenAiCompletionsAdapter
from tidaltolabs.agent_llm.adapters.systemone import SystemOneAdapter


def test_resolve_capability_respects_model_spec_and_override_slot() -> None:
    """resolve_capability 应合并 ModelSpec 显式声明并遵循未静态登记槽位的 override_slot。"""
    cfg = LlmKitConfig(
        providers={"p1": ProviderConfig(id="p1", base_url="http://mock.local/v1")},
        models={
            "m_main": ModelSpec(
                id="m_main",
                provider="p1",
                model_name="qwen3-32b",
                kind="chat",
                api="openai-completions",
                context_window=65536,
                max_output_tokens=4096,
                compat={"reasoning_fallback_into_content": False},
            ),
            "m_alt": ModelSpec(
                id="m_alt",
                provider="p1",
                model_name="deepseek-r1",
                kind="chat",
                api="openai-completions",
                context_window=32768,
                max_output_tokens=2048,
                compat={"reasoning_fallback_into_content": False},
            ),
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="m_main")},
    )
    router = LlmRouter(cfg)
    cap_main = router.resolve_capability("chat.main")
    assert cap_main.context_window == 65536
    assert cap_main.max_output_tokens == 4096
    assert cap_main.reasoning_field == "reasoning_content"

    # 覆盖一个未在 slots 静态声明的临时槽位
    with router.override_slot("chat.temp", "m_alt"):
        cap_alt = router.resolve_capability("chat.temp")
        assert cap_alt.context_window == 32768
        assert cap_alt.max_output_tokens == 2048
        assert cap_alt.reasoning_fallback_into_content is False


def test_top_k_sent_for_non_qwen_and_tool_call_none_index_and_coerce_reasoning() -> None:
    """非 Qwen 模型保留 top_k；ToolCallAccumulator 容忍 index=None；coerce 读取 reasoning_content。"""
    provider = ProviderConfig(id="p1", base_url="http://localhost/v1")
    model = ModelSpec(id="ds", provider="p1", model_name="deepseek-chat", kind="chat", api="openai-completions")
    body = assemble_chat_request(
        provider=provider,
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        tools=[],
        options=ChatOptions(top_k=20),
        stream=False,
    ).body
    assert body["top_k"] == 20

    acc = ToolCallAccumulator()
    acc.feed_delta(
        [
            {"index": None, "id": "call_1", "function": {"name": "fn1", "arguments": '{"a":1}'}},
            {"index": None, "id": "call_2", "function": {"name": "fn2", "arguments": '{"b":2}'}},
        ]
    )
    calls = acc.build()
    assert len(calls) == 2
    assert calls[0].name == "fn1" and calls[0].arguments == {"a": 1}
    assert calls[1].name == "fn2" and calls[1].arguments == {"b": 2}

    msg = coerce_llm_message({"role": "assistant", "reasoning_content": "先想一步", "content": "结论"})
    thinking_blocks = [b.thinking for b in msg.blocks if b.type == "thinking"]
    assert thinking_blocks == ["先想一步"]
    text_blocks = [b.text for b in msg.blocks if b.type == "text"]
    assert text_blocks == ["结论"]


@pytest.mark.asyncio
async def test_openai_adapter_maps_stream_error_and_invalid_json_to_llm_error() -> None:
    """complete() 非 JSON 与 stream() StreamError 均应包装为 LlmError。"""
    adapter = OpenAiCompletionsAdapter()
    provider = ProviderConfig(id="p1", base_url="http://mock.local/v1")
    model = ModelSpec(id="m1", provider="p1", model_name="qwen3-32b", kind="chat", api="openai-completions")

    def _html_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>502 gateway</html>", headers={"content-type": "text/html"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_html_handler)) as client:
        with pytest.raises(LlmError) as exc_info:
            await adapter.complete(
                client=client,
                provider=provider,
                model=model,
                messages=[{"role": "user", "content": "hi"}],
            )
        assert exc_info.value.error_code == "LLM_INVALID_JSON"

    # 非 dict JSON（如 [] / null）也应包装为 LLM_INVALID_JSON
    def _list_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["unexpected"])

    async with httpx.AsyncClient(transport=httpx.MockTransport(_list_handler)) as client:
        with pytest.raises(LlmError) as exc_info2:
            await adapter.complete(
                client=client,
                provider=provider,
                model=model,
                messages=[{"role": "user", "content": "hi"}],
            )
        assert exc_info2.value.error_code == "LLM_INVALID_JSON"

    # stream() 遇到 httpx.StreamError 应包装为 LLM_STREAM_ERROR
    class _BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):  # type: ignore[no-untyped-def]
            raise httpx.StreamClosed()
            yield b""  # pragma: no cover

    def _broken_stream_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_BrokenStream(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_broken_stream_handler)) as client:
        with pytest.raises(LlmError) as exc_info3:
            async for _ in adapter.stream(
                client=client,
                provider=provider,
                model=model,
                messages=[{"role": "user", "content": "hi"}],
            ):
                pass
        assert exc_info3.value.error_code == "LLM_STREAM_ERROR"


def test_systemone_uncertain_cannot_override_unhealthy_diagnostics() -> None:
    """服务端即使返回 uncertain=False，本地 healthy=False 时仍必须维持 uncertain=True。"""
    ans = SystemOneAdapter._parse_answer(
        "q1",
        "categorical",
        {
            "choice": "A",
            "uncertain": False,
            "confidence": "NaN",
            "diagnostics": {"label_mass": 0.25, "argmax_is_label": False},
        },
        min_label_mass=0.80,
        require_diagnostics=True,
    )
    assert ans.diagnostics.healthy is False
    assert ans.uncertain is True
    assert ans.confidence == 0.0

    # inf 不得绕过 label_mass >= min_label_mass 质检
    ans_inf = SystemOneAdapter._parse_answer(
        "q2",
        "choice",
        {"choice": "A", "uncertain": False, "diagnostics": {"label_mass": "inf", "argmax_is_label": True}},
        min_label_mass=0.80,
        require_diagnostics=True,
    )
    assert ans_inf.diagnostics.healthy is False
    assert ans_inf.uncertain is True


@pytest.mark.asyncio
async def test_chat_decision_respects_timeout_sec() -> None:
    """ChatStructuredDecisionAdapter 应严格遵守 timeout_sec 防止降级拖慢主链路。"""
    adapter = ChatStructuredDecisionAdapter()
    provider = ProviderConfig(id="p1", base_url="http://mock.local/v1")
    model = ModelSpec(
        id="dec_chat",
        provider="p1",
        model_name="qwen",
        kind="decision",
        api="chat_structured",
        compat={"target_chat_model": "m_chat"},
    )

    class _SlowChat:
        async def complete(self, *_args: Any, **_kwargs: Any) -> ChatResponse:
            await asyncio.sleep(0.5)
            return ChatResponse(content="{}")

    async with httpx.AsyncClient() as client:
        res = await adapter.decide(
            client=client,
            provider=provider,
            model=model,
            state="hello",
            questions={"q1": DecisionQuestion(type="choice", criteria=["A", "B"], instructions="选")},
            router_resolver=lambda _id: _SlowChat(),
            timeout_sec=0.05,
        )
    assert res.ok is False
    assert res.error_code == "DECISION_TIMEOUT"


@pytest.mark.asyncio
async def test_run_judgment_avoids_multi_layer_retry_amplification_and_supports_overrides() -> None:
    """run_judgment 配 spec.retry_policy 时不触发 Router 内层叠加重试，且透传 chat_options_overrides。"""
    cfg = LlmKitConfig(
        providers={"p1": ProviderConfig(id="p1", base_url="http://mock.local/v1")},
        models={
            "m1": ModelSpec(id="m1", provider="p1", model_name="qwen3-32b", kind="chat", api="openai-completions")
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="m1")},
    )
    router = LlmRouter(cfg, options=RouterOptions(retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.0)))

    calls = 0
    seen_top_k: list[int | None] = []

    async def _fake_complete(
        _self: Any,
        *,
        options: ChatOptions | None = None,
        **_kwargs: Any,
    ) -> ChatResponse:
        nonlocal calls
        calls += 1
        seen_top_k.append(options.top_k if options else None)
        if calls < 2:
            raise LlmError("LLM_NETWORK_ERROR", "transient", status_code=503, retryable=True)
        return ChatResponse(content="OK")

    router.wire_registry.get_chat("openai-completions").complete = _fake_complete.__get__(  # type: ignore[method-assign]
        router.wire_registry.get_chat("openai-completions"),
        OpenAiCompletionsAdapter,
    )
    sleeps: list[float] = []

    async def _fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    spec = JudgmentSpec(
        name="j1",
        output="text",
        max_attempts=1,
        failure_policy="fail_closed",
        max_tokens=128,
        retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0.01, jitter_ratio=0.0),
        chat_options_overrides={"top_k": 15},
    )
    res = await run_judgment(
        spec,
        router=router,
        make_input=lambda _a, _r: JudgmentInput(instruction="判断"),
        sleep_fn=_fake_sleep,
    )
    assert res.outcome == "ok"
    assert res.value == "OK"
    assert calls == 2
    assert seen_top_k == [15, 15]
    assert len(sleeps) == 1

    # spec.retry_policy 预算耗尽后，外层 max_attempts=3 不得再次乘法放大重试
    fail_calls = 0

    async def _always_fail(_self: Any, **_kwargs: Any) -> ChatResponse:
        nonlocal fail_calls
        fail_calls += 1
        raise LlmError("LLM_NETWORK_ERROR", "down", status_code=503, retryable=True)

    router.wire_registry.get_chat("openai-completions").complete = _always_fail.__get__(  # type: ignore[method-assign]
        router.wire_registry.get_chat("openai-completions"),
        OpenAiCompletionsAdapter,
    )
    spec_exhaust = JudgmentSpec(
        name="j2",
        output="text",
        max_attempts=3,
        failure_policy="fail_closed",
        max_tokens=128,
        retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0.0, jitter_ratio=0.0),
    )
    res_fail = await run_judgment(
        spec_exhaust,
        router=router,
        make_input=lambda _a, _r: JudgmentInput(instruction="判断"),
        sleep_fn=_fake_sleep,
    )
    assert res_fail.outcome == "failed"
    assert fail_calls == 2


@pytest.mark.asyncio
async def test_config_explicit_128k_and_ping_override_slot() -> None:
    """YAML 显式声明 128K 不被能力表回落 32K；router.ping() 遵循 override_slot()。"""
    from tidaltolabs.agent_llm import parse_config_dict

    cfg = parse_config_dict(
        {
            "providers": {"p1": {"base_url": "http://mock.local/v1"}},
            "models": {
                "m_local": {
                    "provider": "p1",
                    "model_name": "qwen3-custom-local",
                    "kind": "chat",
                    "api": "openai-completions",
                    "context_window": 128000,
                },
                "m_alt": {
                    "provider": "p1",
                    "model_name": "alt-model",
                    "kind": "chat",
                    "api": "openai-completions",
                },
            },
            "slots": {"chat.main": {"kind": "chat", "primary": "m_local"}},
        }
    )

    def _models_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "alt-model"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_models_handler)) as client:
        router = LlmRouter(cfg, options=RouterOptions(http_client=client))
        assert router.resolve_capability("chat.main").context_window == 128_000
        with router.override_slot("chat.main", "m_alt"):
            ping_res = await router.ping("chat.main")
            assert ping_res.ok is True
            assert ping_res.model == "alt-model"
            assert ping_res.model_available is True


@pytest.mark.asyncio
async def test_b6_rc_llm_fixes_handoff_thinking_streaming_and_router() -> None:
    """集中验证 agent-llm b6 RC 前收口修复：空串 tool_result、artifact_ref、preset 探活、思考剥离与流式异常。"""
    from tidaltolabs.agent_llm import (
        DEFAULT_CHAT_SLOT,
        DEFAULT_DECISION_SLOT,
        DEFAULT_EMBEDDING_SLOT,
        DEFAULT_RERANK_SLOT,
        THINKING_EXTRA_BODY_KEYS,
        ChatOptions,
        JudgmentInput,
        JudgmentSpec,
        LlmError,
        ProviderConfigError,
        RetryPolicy,
        assemble_chat_request,
        parse_config_dict,
        run_judgment,
        to_anthropic_messages,
        to_google_genai_contents,
        to_openai_completions_messages,
        to_openai_responses_input,
    )
    from tidaltolabs.agent_llm.adapters import AnthropicMessagesAdapter, OpenAiResponsesAdapter

    assert DEFAULT_CHAT_SLOT == "chat.main"
    assert DEFAULT_DECISION_SLOT == "decision.default"
    assert DEFAULT_EMBEDDING_SLOT == "embedding.default"
    assert DEFAULT_RERANK_SLOT == "rerank.default"
    assert {"think", "reasoning", "reasoning_effort", "thinking_token_budget"}.issubset(THINKING_EXTRA_BODY_KEYS)

    # 1. 空串 tool 结果保留 call_id；非法 role 抛错；artifact_ref 四端降级
    empty_tool = coerce_llm_message({"role": "tool", "tool_call_id": "call_empty", "name": "sql", "content": ""})
    assert empty_tool.blocks[0].type == "tool_result"
    assert empty_tool.blocks[0].call_id == "call_empty"
    oai_tool = to_openai_completions_messages([empty_tool])
    assert oai_tool == [{"role": "tool", "tool_call_id": "call_empty", "content": ""}]

    with pytest.raises(ValueError, match="非法的消息角色"):
        coerce_llm_message({"role": "moderator", "content": "hi"})

    art_msg = coerce_llm_message(
        {
            "role": "assistant",
            "blocks": [
                {
                    "type": "artifact_ref",
                    "taskUid": "t_1",
                    "taskType": "pdf_export",
                    "title": "导出月报",
                    "status": "succeeded",
                }
            ],
        }
    )
    assert "导出月报" in to_openai_completions_messages([art_msg])[0]["content"]
    assert "导出月报" in to_openai_responses_input([art_msg])[1][0]["content"][0]["text"]
    assert "导出月报" in to_anthropic_messages([art_msg])[1][0]["content"][0]["text"]
    assert "导出月报" in to_google_genai_contents([art_msg])[1][0]["parts"][0]["text"]

    # 2. 死字段移除 + config 严格校验未知 preset 与槽位 kind
    p_zhipu = ProviderConfig.from_preset("zhipu", api_key="k")
    assert not hasattr(p_zhipu, "max_retries")
    with pytest.raises(ProviderConfigError, match="未知 preset"):
        parse_config_dict({"providers": {"x": {"preset": "no_such_gw", "base_url": "http://x"}}, "models": {}})
    with pytest.raises(ProviderConfigError, match="类别不匹配"):
        parse_config_dict(
            {
                "providers": {"p": {"base_url": "http://p/v1"}},
                "models": {"m": {"provider": "p", "kind": "embedding", "api": "openai-embeddings"}},
                "slots": {"chat.main": {"kind": "chat", "primary": "m"}},
            }
        )

    # 3. 智谱 preset.models_endpoint_path 生效 + async with LlmRouter + ping(model_id) + Embedding retry
    visited_paths: list[str] = []
    embed_attempts = 0

    def _mock_transport(req: httpx.Request) -> httpx.Response:
        nonlocal embed_attempts
        visited_paths.append(req.url.path)
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "glm-4"}]})
        if req.url.path.endswith("/embeddings"):
            embed_attempts += 1
            if embed_attempts == 1:
                return httpx.Response(503, json={"error": "busy"})
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})
        return httpx.Response(404)

    async def _no_sleep(_s: float) -> None:
        return None

    cfg = parse_config_dict(
        {
            "providers": {
                "zp": {"preset": "zhipu", "api_key": "k"},
            },
            "models": {
                "zp/glm": {"provider": "zp", "model_name": "glm-4", "kind": "chat", "api": "openai-completions"},
                "zp/emb": {"provider": "zp", "model_name": "emb-1", "kind": "embedding", "api": "openai-embeddings"},
            },
            "slots": {
                "chat.main": {"kind": "chat", "primary": "zp/glm"},
                "embedding.default": {"kind": "embedding", "primary": "zp/emb"},
            },
        }
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport)) as http_client:
        async with LlmRouter(
            cfg,
            options=RouterOptions(
                http_client=http_client,
                retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0.0, jitter_ratio=0.0),
                sleep_fn=_no_sleep,
            ),
        ) as router:
            # preset.models_endpoint_path 生效，路径应为 /api/paas/v4/models 而非 /v4/v1/models
            p_res = await router.ping("zp/glm")
            assert p_res.ok is True
            assert "/api/paas/v4/models" in visited_paths
            assert router.resolve_context_window("zp/glm") > 0

            emb_client = router.embedding()
            assert emb_client.model.id == "zp/emb"
            emb_res = await emb_client.embed(["hello"])
            assert emb_res.vectors == ((0.1, 0.2),)
            assert embed_attempts == 2

            # judgment 未知 chat_options_overrides 必须拒绝
            with pytest.raises(ValueError, match="不支持的字段"):
                await run_judgment(
                    JudgmentSpec(
                        name="bad_override",
                        output="text",
                        max_attempts=1,
                        failure_policy="fail_closed",
                        max_tokens=64,
                        chat_options_overrides={"not_a_valid_field": 1},
                    ),
                    lambda _a, _r: JudgmentInput(instruction="i", materials=[("ctx", "m")]),
                    router=router,
                )

    # 4. Anthropic 思考态抑制 top_k + Responses/Anthropic 流式 error 事件抛 LlmError
    ant_provider = ProviderConfig.from_preset("anthropic", api_key="sk-ant")
    ant_model = cfg.models["zp/glm"].__class__(
        id="ant/c", provider="anthropic", model_name="claude-sonnet-4-5", kind="chat", api="anthropic-messages"
    )
    ant_req = assemble_chat_request(
        provider=ant_provider,
        model=ant_model,
        messages=[{"role": "user", "content": "hi"}],
        options=ChatOptions(
            enable_thinking=True,
            thinking_budget_tokens=2048,
            top_k=40,
            extra_params={"think": True, "keep_me": 1},
        ),
    )
    assert "top_k" not in ant_req.body
    assert "think" not in ant_req.body
    assert ant_req.body["keep_me"] == 1
    assert "dropped_anthropic_top_k_with_thinking" in ant_req.diagnostics

    def _err_sse(body: bytes) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=body)))

    async with _err_sse(b'event: error\ndata: {"error":{"type":"overloaded_error","message":"busy"}}\n\n') as ac:
        with pytest.raises(LlmError, match="busy"):
            async for _ in AnthropicMessagesAdapter().stream(
                client=ac, provider=ant_provider, model=ant_model, messages=[{"role": "user", "content": "hi"}]
            ):
                pass

    oa_provider = ProviderConfig.from_preset("openai", api_key="sk-oa")
    oa_resp_model = cfg.models["zp/glm"].__class__(
        id="oa/r", provider="openai", model_name="gpt-5", kind="chat", api="openai-responses"
    )
    async with _err_sse(
        b'event: response.failed\n'
        b'data: {"type":"response.failed","response":{"error":{"code":"server_error","message":"boom"}}}\n\n'
    ) as ac2:
        with pytest.raises(LlmError, match="boom"):
            async for _ in OpenAiResponsesAdapter().stream(
                client=ac2, provider=oa_provider, model=oa_resp_model, messages=[{"role": "user", "content": "hi"}]
            ):
                pass


async def test_b6_r2_inline_errors_thinking_and_capabilities_fixes() -> None:
    """验证 b6-r2：HTTP200 内联 error、关闭思考不注预算、Google/Anthropic 合并与能力层优先级。"""
    import httpx
    import pytest

    from tidaltolabs.agent_llm import (
        DEFAULT_CAPABILITY_REGISTRY,
        ChatOptions,
        LlmError,
        ModelCapability,
        ModelSpec,
        ProviderConfig,
        assemble_chat_request,
    )
    from tidaltolabs.agent_llm.adapters.google_genai import GoogleGenAiAdapter
    from tidaltolabs.agent_llm.adapters.openai_completions import OpenAiCompletionsAdapter

    # 1. OpenAiCompletionsAdapter 与 GoogleGenAiAdapter 不吞 HTTP 200 内联 error
    def _mock_client(handler: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    p_ds = ProviderConfig.from_preset("dashscope", api_key="sk-ds")
    m_qwen = ModelSpec(
        id="ds/qwen",
        provider="dashscope",
        model_name="qwen3-32b",
        kind="chat",
        api="openai-completions",
        compat={"thinking_budget_field": "thinking_budget"},
    )
    async with _mock_client(
        lambda _r: httpx.Response(200, json={"error": {"code": 502, "message": "bad gateway"}})
    ) as c1:
        with pytest.raises(LlmError, match="bad gateway"):
            await OpenAiCompletionsAdapter().complete(
                client=c1, provider=p_ds, model=m_qwen, messages=[{"role": "user", "content": "hi"}]
            )
    async with _mock_client(
        lambda _r: httpx.Response(200, content=b'data: {"error":{"code":429,"message":"rate limit"}}\n\n')
    ) as c2:
        with pytest.raises(LlmError, match="rate limit"):
            async for _ in OpenAiCompletionsAdapter().stream(
                client=c2, provider=p_ds, model=m_qwen, messages=[{"role": "user", "content": "hi"}]
            ):
                pass

    p_gg = ProviderConfig.from_preset("google", api_key="sk-gg")
    m_gem = ModelSpec(
        id="gg/gem", provider="google", model_name="gemini-2.5-pro", kind="chat", api="google-genai"
    )
    async with _mock_client(
        lambda _r: httpx.Response(200, json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota"}})
    ) as c3:
        with pytest.raises(LlmError, match="quota"):
            await GoogleGenAiAdapter().complete(
                client=c3, provider=p_gg, model=m_gem, messages=[{"role": "user", "content": "hi"}]
            )

    # 2. enable_thinking=False 时绝不注入 thinking_budget_tokens
    m_vllm = ModelSpec(
        id="local/qwen",
        provider="generic",
        model_name="qwen3-32b",
        kind="chat",
        api="openai-completions",
        compat={"thinking_budget_field": "thinking_token_budget"},
    )
    p_gen = ProviderConfig(id="generic", base_url="http://localhost:8000/v1")
    req_off = assemble_chat_request(
        provider=p_gen,
        model=m_vllm,
        messages=[{"role": "user", "content": "hi"}],
        options=ChatOptions(enable_thinking=False, thinking_budget_tokens=2048),
    )
    assert "thinking_token_budget" not in req_off.body

    # 3. Google GenAI extra_params.generationConfig 浅合并 & Anthropic 思考+tool_choice 降级
    req_gg = assemble_chat_request(
        provider=p_gg,
        model=m_gem,
        messages=[{"role": "user", "content": "hi"}],
        options=ChatOptions(max_tokens=1024, extra_params={"generationConfig": {"seed": 7}}),
    )
    assert req_gg.body["generationConfig"]["maxOutputTokens"] == 1024
    assert req_gg.body["generationConfig"]["seed"] == 7

    p_ant = ProviderConfig.from_preset("anthropic", api_key="sk-ant")
    m_ant = ModelSpec(
        id="ant/c", provider="anthropic", model_name="claude-3-7-sonnet", kind="chat", api="anthropic-messages"
    )
    req_ant = assemble_chat_request(
        provider=p_ant,
        model=m_ant,
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
        options=ChatOptions(enable_thinking=True, tool_choice="required"),
    )
    assert req_ant.body["tool_choice"] == {"type": "auto"}
    assert "downgraded_anthropic_tool_choice_with_thinking" in req_ant.diagnostics

    # 4. 四层优先级：moonshot preset 不覆写 moonshot-v1-8k thinking_toggle="none"，generic preset 自定义行可匹配
    p_ms = ProviderConfig.from_preset("moonshot", api_key="sk-ms")
    cap_ms = DEFAULT_CAPABILITY_REGISTRY.resolve(
        "moonshot-v1-8k",
        provider_preset=p_ms.preset,
        preset_compat=ProviderConfig.from_preset("moonshot").default_headers,
    )
    from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY

    ms_preset = DEFAULT_PRESET_REGISTRY.get("moonshot")
    assert ms_preset is not None
    cap_ms2 = DEFAULT_CAPABILITY_REGISTRY.resolve(
        "moonshot-v1-8k", provider_preset="moonshot", preset_compat=ms_preset.default_compat
    )
    assert cap_ms.thinking_toggle == "none"
    assert cap_ms2.thinking_toggle == "none"

    from tidaltolabs.agent_llm import ModelCapabilityRegistry

    reg = ModelCapabilityRegistry(
        (ModelCapability(match="custom-x", kind="exact", provider_preset="generic", context_window=77_000),)
    )
    assert reg.resolve("custom-x", provider_preset="generic").context_window == 77_000


async def test_b6_r2_router_override_decision_gemini_ping_and_handoff(tmp_path: Any) -> None:
    """验证 b6-r2：路由覆盖优先级、空决策 JSON 拒绝、Gemini ping、handoff 重映射与坏 JSON 包装。"""
    import httpx
    import pytest

    from tidaltolabs.agent_llm import (
        DecisionQuestion,
        LlmContentBlock,
        LlmMessage,
        LlmRouter,
        ProviderConfigError,
        load_config_file,
        prepare_handoff_messages,
    )

    def _mock_client(handler: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    # 5. LlmRouter override > slot > model 统一解析，以及 Gemini /models 探活解析
    router = LlmRouter.from_dict(
        {
            "providers": {
                "p1": {"preset": "google", "api_key": "k1"},
            },
            "models": {
                "shared": {
                    "provider": "p1",
                    "model_name": "gemini-2.5-flash",
                    "kind": "chat",
                    "api": "google-genai",
                    "context_window": 100_000,
                },
                "big": {
                    "provider": "p1",
                    "model_name": "gemini-2.5-pro",
                    "kind": "chat",
                    "api": "google-genai",
                    "context_window": 500_000,
                },
                "dec": {
                    "provider": "p1",
                    "model_name": "chat",
                    "kind": "decision",
                    "api": "chat-structured-decision",
                    "compat": {"target_chat_model": "shared"},
                },
            },
            "slots": {
                "shared": {"kind": "chat", "primary": "shared"},
                "chat.default": {"kind": "chat", "primary": "shared"},
                "decision.default": {"kind": "decision", "primary": "dec"},
            },
        }
    )
    with router.override_slot("shared", "big"):
        assert router.resolve_context_window("shared") == 500_000

    # 6. ChatStructuredDecisionAdapter 拒绝空回答 JSON {} & Gemini ping /models
    async def _empty_decision_router_setup() -> None:
        from tidaltolabs.agent_llm.adapters.chat_decision import ChatStructuredDecisionAdapter

        async with _mock_client(
            lambda _r: httpx.Response(200, json={"choices": [{"message": {"content": '{"q1": {}}'}}]})
        ) as c_dec:
            r_chat = LlmRouter.from_dict(
                {
                    "providers": {"p": {"base_url": "http://mock/v1", "api_key": "k"}},
                    "models": {
                        "c": {"provider": "p", "model_name": "gpt-4o", "kind": "chat", "api": "openai-completions"},
                        "d": {
                            "provider": "p",
                            "model_name": "d",
                            "kind": "decision",
                            "api": "chat-structured-decision",
                            "compat": {"target_chat_model": "c"},
                        },
                    },
                    "slots": {"decision.default": {"kind": "decision", "primary": "d"}},
                },
                options=RouterOptions(http_client=c_dec),
            )
            res = await ChatStructuredDecisionAdapter().decide(
                client=c_dec,
                provider=r_chat.config.providers["p"],
                model=r_chat.config.models["d"],
                state="input",
                questions={"q1": DecisionQuestion(type="choice", instructions="选", criteria={"a": "A"})},
                router_resolver=r_chat.chat_by_model,
            )
            assert not res.ok and res.error_code == "DECISION_CHAT_INVALID_JSON"

        async with _mock_client(
            lambda _r: httpx.Response(200, json={"models": [{"name": "models/gemini-2.5-pro"}]})
        ) as c_ping:
            r_gem = LlmRouter(router.config, options=RouterOptions(http_client=c_ping))
            with r_gem.override_slot("shared", "big"):
                p_gem = await r_gem.ping("shared")
                assert p_gem.ok and p_gem.model_available and "gemini-2.5-pro" in p_gem.models

    await _empty_decision_router_setup()
    await router.aclose()

    # 7. prepare_handoff_messages 同步重映射 metadata.thought_signatures
    long_id = "call_" + ("x" * 80)
    msgs = prepare_handoff_messages(
        [
            LlmMessage(
                role="assistant",
                blocks=(LlmContentBlock(type="tool_call", call_id=long_id, name="fn", arguments={}),),
                metadata={"thought_signatures": {long_id: "sig_abc"}},
            )
        ],
        target_api="google-genai",
    )
    new_call_id = msgs[0].blocks[0].call_id
    assert new_call_id != long_id
    assert msgs[0].metadata["thought_signatures"][new_call_id] == "sig_abc"

    # 8. config 错误包装 ProviderConfigError
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken", encoding="utf-8")
    with pytest.raises(ProviderConfigError):
        load_config_file(bad_json)
