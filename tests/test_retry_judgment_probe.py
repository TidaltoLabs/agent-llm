"""retry / judgment / probe 与 LlmRouter 退避重试完整单元测试。"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from tidaltolabs.agent_llm import (
    ChatOptions,
    ChatResponse,
    JudgmentInput,
    JudgmentSpec,
    LlmError,
    LlmMessage,
    LlmRouter,
    RetryPolicy,
    TokenUsage,
    ToolCall,
    Verdict,
    build_judgment_messages,
    complete_with_truncation_retry,
    is_retryable_error,
    is_truncated,
    pick_forced_tool_call,
    probe_context_window,
    run_judgment,
    run_with_transient_retry,
)


def _router_cfg(*, fallbacks: list[str] | None = None) -> dict[str, Any]:
    return {
        "providers": {
            "ds": {"api_type": "openai-completions", "base_url": "https://api.example.com/v1", "api_key": "sk-test"}
        },
        "models": {
            "primary_m": {
                "provider": "ds",
                "model_name": "deepseek-chat",
                "kind": "chat",
                "api": "openai-completions",
            },
            "backup_m": {
                "provider": "ds",
                "model_name": "qwen3.8-27b",
                "kind": "chat",
                "api": "openai-completions",
            },
        },
        "slots": {
            "chat.main": {
                "primary": "primary_m",
                "fallbacks": fallbacks or [],
                "kind": "chat",
            }
        },
    }


def test_retry_policy_and_is_retryable_and_truncated() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=1, base_delay_seconds=-0.1)

    policy = RetryPolicy(max_attempts=3, base_delay_seconds=0.5, max_delay_seconds=1.5)
    assert is_retryable_error(LlmError("RATE", "429", status_code=429, retryable=True), policy=policy) is True
    assert is_retryable_error(LlmError("BAD_REQ", "400", status_code=400, retryable=False), policy=policy) is False
    assert is_retryable_error(httpx.ReadTimeout("timeout"), policy=policy) is True
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    assert (
        is_retryable_error(httpx.HTTPStatusError("502", request=req, response=httpx.Response(502, request=req)))
        is True
    )
    assert (
        is_retryable_error(httpx.HTTPStatusError("401", request=req, response=httpx.Response(401, request=req)))
        is False
    )
    assert is_retryable_error(ValueError("bad value")) is False

    # 截断判据：length / max_tokens 与 finish_reason="tool_calls" 但 completion_tokens >= max_tokens
    r_len = ChatResponse(content="half", finish_reason="length", usage=TokenUsage(completion_tokens=10))
    assert is_truncated(r_len) is True

    r_tc_trunc = ChatResponse(
        content="",
        finish_reason="tool_calls",
        usage=TokenUsage(completion_tokens=100),
    )
    assert is_truncated(r_tc_trunc, max_tokens=100) is True
    assert is_truncated(r_tc_trunc, max_tokens=200) is False


@pytest.mark.asyncio
async def test_transient_retry_router_backoff_fallback_and_stream() -> None:
    delays: list[float] = []

    async def fake_sleep(d: float) -> None:
        delays.append(d)

    # 1. CancelledError 绝不被吞
    async def cancelled_fn() -> str:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await run_with_transient_retry(cancelled_fn, policy=RetryPolicy(max_attempts=3), sleep_fn=fake_sleep)

    # 2. LlmRouter complete(): 主模型 2 次 503 后退避第 3 次命中，不切备选模型
    calls: list[str] = []

    def handler_recover(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body["model"])
        if len(calls) < 3:
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "recovered"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    router = LlmRouter.from_dict(
        _router_cfg(fallbacks=["backup_m"]),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_recover)),
        retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.2, max_delay_seconds=0.3),
    )
    router._sleep_fn = fake_sleep
    try:
        res = await router.chat("chat.main").complete([LlmMessage.text("user", "hi")])
        assert res.content == "recovered"
        assert calls == ["deepseek-chat", "deepseek-chat", "deepseek-chat"]
        assert delays == [0.2, 0.3]
    finally:
        await router.aclose()

    # 3. complete_with_truncation_retry 翻倍重试
    calls_trunc: list[int | None] = []

    def handler_trunc(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls_trunc.append(body.get("max_tokens"))
        if len(calls_trunc) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "cut"}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 100},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "full answer"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 120},
            },
        )

    router_t = LlmRouter.from_dict(
        _router_cfg(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_trunc)),
    )
    try:
        full = await complete_with_truncation_retry(
            router_t.chat("chat.main"),
            [LlmMessage.text("user", "long")],
            options=ChatOptions(max_tokens=100),
            max_truncation_retries=2,
            max_tokens_cap=500,
        )
        assert full.content == "full answer"
        assert calls_trunc == [100, 200]

        # max_tokens=None 时不触发翻倍重试
        no_budget = await complete_with_truncation_retry(
            router_t.chat("chat.main"),
            [LlmMessage.text("user", "short")],
            options=ChatOptions(max_tokens=None),
            max_truncation_retries=2,
        )
        assert no_budget.content == "full answer"
    finally:
        await router_t.aclose()

    # 4. 流式首帧前可退避切换备选，已吐字后中断直接上抛不切备选
    stream_models: list[str] = []

    def handler_stream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        stream_models.append(body["model"])
        if body["model"] == "deepseek-chat":
            return httpx.Response(503, json={"error": {"message": "down"}})
        sse = (
            'data: {"choices": [{"delta": {"content": "来自备选"}, "finish_reason": null}]}\n\n'
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

    router_s = LlmRouter.from_dict(
        _router_cfg(fallbacks=["backup_m"]),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_stream)),
        retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0.01),
    )
    router_s._sleep_fn = fake_sleep
    try:
        chunks = [c.delta async for c in router_s.chat("chat.main").stream([LlmMessage.text("user", "hi")])]
        assert "".join(chunks) == "来自备选"
        assert stream_models == ["deepseek-chat", "deepseek-chat", "qwen3.8-27b"]
    finally:
        await router_s.aclose()


@pytest.mark.asyncio
async def test_judgment_spec_and_run_judgment() -> None:
    with pytest.raises(ValueError):
        JudgmentSpec(
            name="bad",
            output="text",
            max_attempts=1,
            failure_policy="fail_closed",
            fallback=lambda: "never",
            max_tokens=100,
        )
    with pytest.raises(ValueError):
        JudgmentSpec(
            name="bad_tokens",
            output="text",
            max_attempts=1,
            failure_policy="fail_open",
            max_tokens=0,
        )
    with pytest.raises(ValueError):
        JudgmentSpec(
            name="bad_policy",
            output="text",
            max_attempts=1,
            failure_policy="invalid",  # type: ignore[arg-type]
            max_tokens=10,
        )
    with pytest.raises(ValueError):
        JudgmentSpec(
            name="bad_attempts",
            output="text",
            max_attempts=0,
            failure_policy="fail_open",
            max_tokens=10,
        )
    with pytest.raises(ValueError):
        JudgmentSpec(
            name="bad_output",
            output="json",  # type: ignore[arg-type]
            max_attempts=1,
            failure_policy="fail_open",
            max_tokens=10,
        )

    msgs = build_judgment_messages(
        "任务说明",
        [("材料A", "有效内容"), ("空材料", "   "), ("None材料", None)],
        "请判断",
    )
    assert len(msgs) == 2
    assert msgs[0].role == "system"
    sys_text = msgs[0].blocks[0].text
    assert "## 材料A\n有效内容" in sys_text
    assert "空材料" not in sys_text
    assert msgs[1].role == "user"

    # 单工具名漂移容错
    resp_drift = ChatResponse(
        content="",
        tool_calls=(ToolCall(id="1", name="is_genuine", arguments={"is_genuine": False}),),
    )
    picked = pick_forced_tool_call(resp_drift, "submit_recheck", tolerate_name_drift=True)
    assert picked is not None and picked.arguments == {"is_genuine": False}
    assert pick_forced_tool_call(resp_drift, "submit_recheck", tolerate_name_drift=False) is None

    # 1. tool 模式 + validate feedback 第2次通过 + 观测回调
    attempts_seen: list[int] = []
    directives_seen: list[str] = []
    schema = [
        {
            "type": "function",
            "function": {
                "name": "repair_args",
                "parameters": {"type": "object", "properties": {"count": {"type": "integer"}}},
            },
        }
    ]
    spec_tool = JudgmentSpec(
        name="repair_test",
        output="tool",
        output_tool=lambda: schema,
        max_attempts=2,
        failure_policy="fail_open",
        fallback=lambda: {"count": -1},
        validate=lambda args: Verdict(ok=args.get("count", 0) > 0, feedback="count 必须 > 0"),
        max_tokens=200,
        tolerate_name_drift=True,
    )

    req_idx = 0

    def handler_judgment(request: httpx.Request) -> httpx.Response:
        nonlocal req_idx
        req_idx += 1
        body = json.loads(request.content.decode("utf-8"))
        directives_seen.append(body["messages"][1]["content"])
        if req_idx == 1:
            args_str = '{"count": 0}'
            fn_name = "count"  # 顺带测名漂移容错
        else:
            args_str = '{"count": 5}'
            fn_name = "repair_args"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"c_{req_idx}",
                                    "type": "function",
                                    "function": {"name": fn_name, "arguments": args_str},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
        )

    router_j = LlmRouter.from_dict(
        _router_cfg(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_judgment)),
    )
    try:
        res_ok = await run_judgment(
            spec_tool,
            lambda att, rej: JudgmentInput("修参数", [("入参", "{}")], f"attempt={att}; err={rej}"),
            router=router_j,
            slot="chat.main",
            on_attempt=lambda _name, att: attempts_seen.append(att),
        )
        assert res_ok.outcome == "ok"
        assert res_ok.value == {"count": 5}
        assert res_ok.attempts == 2
        assert attempts_seen == [1, 2]
        assert "err=count 必须 > 0" in directives_seen[1]
    finally:
        await router_j.aclose()

    # 2. fail_closed 截断 / 报错耗尽返回 failed；text reasoning fallback 成功
    def handler_fail_or_text(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("max_tokens") == 50:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "cut"}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 50},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "", "reasoning_content": "兜底文本答案"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 10},
            },
        )

    router_f = LlmRouter.from_dict(
        _router_cfg(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_fail_or_text)),
    )
    try:
        spec_closed = JudgmentSpec(
            name="recheck_closed",
            output="text",
            max_attempts=1,
            failure_policy="fail_closed",
            max_tokens=50,
        )
        r_closed = await run_judgment(
            spec_closed,
            lambda _a, _r: JudgmentInput("指令", [], "判断"),
            router=router_f,
            model_id="primary_m",
        )
        assert r_closed.outcome == "failed"
        assert r_closed.error == "truncated"
        assert r_closed.value is None

        spec_text = JudgmentSpec(
            name="text_fallback",
            output="text",
            max_attempts=1,
            failure_policy="fail_open",
            fallback=lambda: "default",
            max_tokens=300,
        )
        r_text = await run_judgment(
            spec_text,
            lambda _a, _r: JudgmentInput("指令", [], "生成"),
            router=router_f,
            model_id="primary_m",
        )
        assert r_text.outcome == "ok"
        assert r_text.value == "兜底文本答案"

        # 3. fail_open fallback 路径 + on_complete 异步回调 + 异常吞并进入下一尝试
        completed_outcomes: list[str] = []

        def handler_err(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": {"message": "bad request"}})

        router_err = LlmRouter.from_dict(
            _router_cfg(),
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_err)),
        )
        try:
            async def _on_done(_name: str, res: Any) -> None:
                completed_outcomes.append(res.outcome)

            spec_fallback = JudgmentSpec(
                name="open_fallback",
                output="tool",
                output_tool=schema,
                max_attempts=1,
                failure_policy="fail_open",
                fallback=lambda: {"count": 99},
                max_tokens=200,
                retry_policy=RetryPolicy(max_attempts=1),
            )
            r_fb = await run_judgment(
                spec_fallback,
                lambda _a, _r: JudgmentInput("修参数", [], "修"),
                router=router_err,
                slot="chat.main",
                on_complete=_on_done,
            )
            assert r_fb.outcome == "fallback"
            assert r_fb.value == {"count": 99}
            assert r_fb.error == "exception"
            assert completed_outcomes == ["fallback"]
        finally:
            await router_err.aclose()
    finally:
        await router_f.aclose()

    # 4. no_output 场景（空文本与空工具调用）及 tool_choice 透传
    seen_tool_choices: list[Any] = []

    def handler_empty(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_tool_choices.append(body.get("tool_choice"))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": ""}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            },
        )

    router_empty = LlmRouter.from_dict(
        _router_cfg(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_empty)),
    )
    try:
        r_empty_text = await run_judgment(
            JudgmentSpec(
                name="empty_text",
                output="text",
                max_attempts=1,
                failure_policy="fail_closed",
                max_tokens=50,
            ),
            lambda _a, _r: JudgmentInput("指令", [], "输出"),
            router=router_empty,
            slot="chat.main",
        )
        assert r_empty_text.outcome == "failed" and r_empty_text.error == "no_output"

        r_empty_tool = await run_judgment(
            JudgmentSpec(
                name="empty_tool",
                output="tool",
                output_tool=schema,
                tool_choice="required",
                max_attempts=1,
                failure_policy="fail_open",
                fallback=lambda: {"count": 0},
                max_tokens=50,
            ),
            lambda _a, _r: JudgmentInput("指令", [], "输出"),
            router=router_empty,
            slot="chat.main",
        )
        assert r_empty_tool.outcome == "fallback"
        assert r_empty_tool.error == "no_output"
        assert r_empty_tool.value == {"count": 0}
        assert seen_tool_choices == [None, "required"]
    finally:
        await router_empty.aclose()


@pytest.mark.asyncio
async def test_probe_context_window_double_secret() -> None:
    calls = 0

    def handler_probe(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][0]["content"]
        head_line = [ln for ln in prompt.splitlines() if "开头口令" in ln][0]
        head_secret = head_line.split("开头口令）：")[1].split("。")[0]
        mid_line = [ln for ln in prompt.splitlines() if "中间口令：" in ln][0]
        mid_secret = mid_line.split("中间口令：")[1].rstrip("】")

        if calls == 1:
            # 32K 档首次瞬时 502，二次重试双口令完整召回
            return httpx.Response(502, json={"error": {"message": "hiccup"}})
        if calls == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": f"{head_secret},{mid_secret}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 31000, "completion_tokens": 8},
                },
            )
        # 64K 档模拟网关截掉中间（只返回头口令，丢失中间口令）
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": f"{head_secret},MISSING"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 62000, "completion_tokens": 8},
            },
        )

    router_p = LlmRouter.from_dict(
        _router_cfg(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_probe)),
    )
    try:
        report = await probe_context_window(
            router_p,
            slot="chat.main",
            sizes=(32_000, 64_000, 128_000),
            seed="fixed-test-seed",
            transient_attempts=2,
        )
        assert report.best_recalled_prompt_tokens == 31000
        assert len(report.probes) == 2
        assert report.probes[0].recalled is True and report.probes[0].attempts == 2
        assert report.probes[1].head_ok is True
        assert report.probes[1].mid_ok is False
        assert report.probes[1].recalled is False
    finally:
        await router_p.aclose()
