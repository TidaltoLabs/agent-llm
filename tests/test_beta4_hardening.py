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
    router = LlmRouter(cfg, retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.0))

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
        router = LlmRouter(cfg, http_client=client)
        assert router.resolve_capability("chat.main").context_window == 128_000
        with router.override_slot("chat.main", "m_alt"):
            ping_res = await router.ping("chat.main")
            assert ping_res.ok is True
            assert ping_res.model == "alt-model"
            assert ping_res.model_available is True
