"""retry / judgment / probe 与 LlmRouter 退避重试完整单元测试。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from tidaltolabs.agent_llm import (
    ChatOptions,
    ChatResponse,
    DecisionQuestion,
    JudgmentInput,
    JudgmentSpec,
    LlmContentBlock,
    LlmError,
    LlmMessage,
    LlmRouter,
    RetryPolicy,
    RouterOptions,
    TokenUsage,
    ToolCall,
    Verdict,
    build_judgment_messages,
    build_window_probe_messages,
    complete_with_truncation_retry,
    compute_backoff_delay,
    is_malformed_tool_args,
    is_retryable_error,
    is_truncated,
    normalize_model_name,
    pick_forced_tool_call,
    probe_context_window,
    run_judgment,
    run_with_transient_retry,
    to_anthropic_messages,
    to_google_genai_contents,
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
        options=RouterOptions(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_recover)),
            retry_policy=RetryPolicy(
                max_attempts=3, base_delay_seconds=0.2, max_delay_seconds=0.3, jitter_ratio=0.0
            ),
        ),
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
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_trunc))),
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
        options=RouterOptions(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_stream)),
            retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0.01),
        ),
    )
    router_s._sleep_fn = fake_sleep
    try:
        chunks = [c.delta async for c in router_s.chat("chat.main").stream([LlmMessage.text("user", "hi")])]
        assert "".join(chunks) == "来自备选"
        assert stream_models == ["deepseek-chat", "deepseek-chat", "qwen3.8-27b"]
    finally:
        await router_s.aclose()


def test_judgment_spec_validation_messages_and_drift() -> None:
    """验证 JudgmentSpec 参数校验、build_judgment_messages 与工具名漂移容错。"""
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


def _sample_judgment_tool_schema() -> list[dict[str, Any]]:
    """构造判定测试共用的单工具 schema。"""
    return [
        {
            "type": "function",
            "function": {
                "name": "repair_args",
                "parameters": {"type": "object", "properties": {"count": {"type": "integer"}}},
            },
        }
    ]


@pytest.mark.asyncio
async def test_run_judgment_tool_repair_and_feedback() -> None:
    """验证 tool 模式 validate feedback 第 2 次修正通过与尝试观测回调。"""
    # 1. tool 模式 + validate feedback 第2次通过 + 观测回调
    attempts_seen: list[int] = []
    directives_seen: list[str] = []
    schema = _sample_judgment_tool_schema()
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
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_judgment))),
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


@pytest.mark.asyncio
async def test_run_judgment_fail_closed_fallback_and_no_output() -> None:
    """验证 fail_closed 截断、reasoning fallback、fail_open 异常兜底与 no_output 场景。"""
    schema = _sample_judgment_tool_schema()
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
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_fail_or_text))),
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
            options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_err))),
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
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_empty))),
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
        head_line = [ln for ln in prompt.splitlines() if "HEAD_TOKEN) is:" in ln][0]
        head_secret = head_line.split("HEAD_TOKEN) is:")[1].split(".")[0].strip()
        mid_line = [ln for ln in prompt.splitlines() if ln.startswith("[MIDDLE_TOKEN:")][0]
        mid_secret = mid_line.split("[MIDDLE_TOKEN:")[1].rstrip("]").strip()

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
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_probe))),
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


@pytest.mark.asyncio
async def test_m01_judgment_malformed_json_truncation_double_and_4xx_stop() -> None:
    """验证 M01 修复：畸形 tool JSON 拒收、截断自动翻倍预算、配置错误立即抛出、4xx 不浪费重试。"""
    bad_schema_spec = JudgmentSpec(
        name="bad_cfg",
        output="tool",
        output_tool=[],
        max_attempts=2,
        failure_policy="fail_closed",
        max_tokens=64,
    )
    router_noop = LlmRouter.from_dict(_router_cfg())
    try:
        with pytest.raises(ValueError, match="output_tool 解析为空"):
            await run_judgment(
                bad_schema_spec,
                lambda _a, _r: JudgmentInput("指令", [], "输出"),
                router=router_noop,
            )
    finally:
        await router_noop.aclose()

    tool_schema = [{"type": "function", "function": {"name": "judge", "parameters": {"type": "object"}}}]
    seen_max_tokens: list[int | None] = []
    call_idx = 0

    def handler_mixed(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_max_tokens.append(body.get("max_tokens"))
        if call_idx == 1:
            # 第一次返回畸形 tool arguments，应被 is_malformed_tool_args 拦截而不能直接返回 ok
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [{"id": "c1", "function": {"name": "judge", "arguments": "{bad json"}}],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        if call_idx == 2:
            # 第二次模拟 length 截断，应触发下轮 max_tokens 翻倍
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "cut"}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 64},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [{"id": "c2", "function": {"name": "judge", "arguments": '{"ok": true}'}}],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 12},
            },
        )

    router_m = LlmRouter.from_dict(
        _router_cfg(),
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_mixed))),
    )
    try:
        res = await run_judgment(
            JudgmentSpec(
                name="repair_tool",
                output="tool",
                output_tool=tool_schema,
                max_attempts=3,
                max_tokens=64,
                failure_policy="fail_closed",
            ),
            lambda _a, _r: JudgmentInput("指令", [], "输出"),
            router=router_m,
        )
        assert res.outcome == "ok"
        assert res.value == {"ok": True}
        assert seen_max_tokens == [64, 64, 128]
    finally:
        await router_m.aclose()

    # 400 不可重试错误应立即中止循环，不再浪费尝试次数
    attempts_400 = 0

    def handler_400(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts_400
        attempts_400 += 1
        return httpx.Response(400, json={"error": {"message": "invalid schema"}})

    router_400 = LlmRouter.from_dict(
        _router_cfg(),
        options=RouterOptions(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_400)),
            retry_policy=RetryPolicy(max_attempts=1),
        ),
    )
    try:
        res_400 = await run_judgment(
            JudgmentSpec(name="bad_req", output="text", max_attempts=3, failure_policy="fail_closed", max_tokens=64),
            lambda _a, _r: JudgmentInput("指令", [], "输出"),
            router=router_400,
        )
        assert res_400.outcome == "failed"
        assert res_400.error == "exception"
        assert attempts_400 == 1
    finally:
        await router_400.aclose()


@pytest.mark.asyncio
async def test_m01_retry_jitter_retry_after_and_stream_error_body() -> None:
    """验证 jitter、Retry-After 头解析、状态码覆盖及流式未读错误体安全读取。"""
    policy = RetryPolicy(max_attempts=3, base_delay_seconds=1.0, max_delay_seconds=10.0, jitter_ratio=0.25)
    for _ in range(10):
        d = compute_backoff_delay(1, policy=policy)
        assert 0.75 <= d <= 1.25

    err_ra = LlmError("RATE", "429", status_code=429, retryable=True, retry_after=3.5)
    assert compute_backoff_delay(
        1,
        policy=RetryPolicy(max_attempts=3, base_delay_seconds=1.0, max_delay_seconds=10.0, jitter_ratio=0.0),
        exc=err_ra,
    ) == pytest.approx(3.5)
    assert 3.5 * 0.75 <= compute_backoff_delay(1, policy=policy, exc=err_ra) <= 3.5 * 1.25
    # 即使构造函数误设 retryable=True，显式 policy.retry_status_codes 仍以 400 为不可重试
    assert is_retryable_error(LlmError("BAD", "400", status_code=400, retryable=True), policy=policy) is False

    # 流式端点返回 429 AsyncByteStream + Retry-After，验证 raise_for_http_error_async 能完整读体而不报错
    class _Stream429(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'{"error":{"message":"rate limit exceeded"}}'

    def handler_stream_429(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "2"}, stream=_Stream429())

    router_s = LlmRouter.from_dict(
        _router_cfg(),
        options=RouterOptions(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_stream_429)),
            retry_policy=RetryPolicy(max_attempts=1),
        ),
    )
    try:
        with pytest.raises(LlmError) as exc_info:
            async for _chunk in router_s.chat("chat.main").stream([LlmMessage.text("user", "hi")]):
                pass
        assert exc_info.value.status_code == 429
        assert exc_info.value.retry_after == pytest.approx(2.0)
        assert "rate limit exceeded" in str(exc_info.value)
    finally:
        await router_s.aclose()


@pytest.mark.asyncio
async def test_m01_reload_defers_close_chat_decision_zero_conf_handoff_and_probe_isolation() -> None:
    """验证热重载延迟退役、confidence=0.0 保留、跨 Wire tool 合并与探针不切 fallback。"""
    # 1. ChatStructuredDecisionAdapter 保留 confidence=0.0
    cfg = _router_cfg()
    cfg["models"]["dec_m"] = {
        "provider": "ds",
        "model_name": "deepseek-chat",
        "kind": "decision",
        "api": "chat-structured-decision",
        "compat": {"target_chat_model": "primary_m"},
    }
    cfg["slots"]["decision.default"] = {"kind": "decision", "primary": "dec_m"}

    def handler_dec_zero(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"q1":{"choice":"no","confidence":0.0}}'}}]},
        )

    router_dec = LlmRouter.from_dict(
        cfg,
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_dec_zero))),
    )
    try:
        dec_res = await router_dec.decision("decision.default").decide(
            "ctx",
            {"q1": DecisionQuestion(type="choice", instructions="ok?", criteria=["yes", "no"])},
        )
        assert dec_res.ok is True
        assert dec_res.answers["q1"].confidence == 0.0
    finally:
        await router_dec.aclose()

    # 2. LlmRouter.reload() 在流式借用期间延迟退役旧客户端，退出后才关闭
    router_owned = LlmRouter.from_dict(_router_cfg())
    try:
        p = router_owned.config.providers["ds"]
        async with router_owned._borrow_http_client(p) as old_client:
            new_cfg = _router_cfg()
            new_cfg["providers"]["ds"]["timeout_ms"] = 12345
            from tidaltolabs.agent_llm import parse_config_dict

            await router_owned.reload(parse_config_dict(new_cfg))
            assert not old_client.is_closed
        assert old_client.is_closed
    finally:
        await router_owned.aclose()

    # 3. 连续 tool 消息在 Anthropic / Google Wire 合并为同一 user 轮次 + org/ 前缀归一化
    msgs = [
        LlmMessage.text("user", "hi"),
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="tool_call", call_id="t1", name="search", arguments={"q": "a"}),
                LlmContentBlock(type="tool_call", call_id="t2", name="calc", arguments={"x": 1}),
            ),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="t1", name="search", content="res1"),),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="t2", name="calc", content="res2"),),
        ),
    ]
    _, anth = to_anthropic_messages(msgs)
    assert len(anth) == 3
    assert anth[2]["role"] == "user"
    assert len(anth[2]["content"]) == 2
    _, g_contents = to_google_genai_contents(msgs)
    assert len(g_contents) == 3
    assert g_contents[2]["role"] == "user"
    assert len(g_contents[2]["parts"]) == 2
    assert normalize_model_name("deepseek-ai/DeepSeek-V3") == "deepseek-v3"
    assert is_malformed_tool_args({"_raw": "{broken"}) is True

    # 4. probe_context_window 仅探测主模型（不切 fallback）且遇到 400 立即停测并统计 total_prompt_tokens
    probed_models: list[str] = []

    def handler_probe_iso(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        probed_models.append(body["model"])
        return httpx.Response(400, json={"error": {"message": "context length exceeded"}})

    router_iso = LlmRouter.from_dict(
        _router_cfg(fallbacks=["backup_m"]),
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler_probe_iso))),
    )
    try:
        rep = await probe_context_window(
            router_iso,
            slot="chat.main",
            sizes=(32_000, 64_000),
            transient_attempts=3,
        )
        assert probed_models == ["deepseek-chat"]
        assert len(rep.probes) == 1
        assert rep.probes[0].attempts == 1
        assert rep.total_prompt_tokens == 0
    finally:
        await router_iso.aclose()


async def test_m01_review_fixes_retry_adapters_and_handoff() -> None:
    """复审回归：RetryPolicy 语义、Responses incomplete、Anthropic 截断/同角合并与 file 往返。"""
    from tidaltolabs.agent_llm import (
        ChatResponse,
        ChatStructuredDecisionAdapter,
        DecisionQuestion,
        LlmError,
        ModelSpec,
        OpenAiResponsesAdapter,
        coerce_llm_message,
        parse_config_dict,
        to_openai_completions_messages,
    )
    from tidaltolabs.agent_llm.adapters.anthropic_messages import AnthropicMessagesAdapter

    # 1. is_retryable_error 绝不误重试 retryable=False 的 LlmError，且保留 408 与网络超时
    det_err = LlmError("BAD_SCHEMA", "deterministic", status_code=500, retryable=False)
    assert is_retryable_error(det_err) is False
    assert is_retryable_error(det_err, policy=RetryPolicy(max_attempts=3)) is False
    err_408 = LlmError("UPSTREAM_HTTP_408", "timeout", status_code=408, retryable=True)
    assert is_retryable_error(err_408, policy=RetryPolicy(max_attempts=3)) is True
    err_net = LlmError("LLM_TIMEOUT", "net", status_code=504, retryable=True)
    assert is_retryable_error(err_net, policy=RetryPolicy(retry_status_codes=frozenset({429}))) is True

    # 2. OpenAiResponsesAdapter: response.incomplete 无 status 字段仍识别 incomplete_details
    assert (
        OpenAiResponsesAdapter._resolve_finish_reason(
            {"incomplete_details": {"reason": "max_output_tokens"}},
            [],
            force_incomplete=True,
        )
        == "max_output_tokens"
    )

    # 3. AnthropicMessagesAdapter: 流式未闭合 tool_use 块 flush + 非流式非 dict input 保留 _raw
    anth_sse = (
        'event: content_block_start\n'
        'data: {"type":"content_block_start","index":0,'
        '"content_block":{"type":"tool_use","id":"tu_1","name":"search"}}\n\n'
        'event: content_block_delta\n'
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"input_json_delta","partial_json":"{\\"q\\": 1"}}\n\n'
        'event: message_delta\n'
        'data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"}}\n\n'
    )
    anth_adapter = AnthropicMessagesAdapter()
    cfg_anth = parse_config_dict(
        {
            "providers": {"ant": {"id": "ant", "base_url": "http://mock.local"}},
            "models": {
                "c": {"id": "c", "provider": "ant", "model_name": "c", "kind": "chat", "api": "anthropic-messages"}
            },
            "slots": {"chat.main": {"slot": "chat.main", "kind": "chat", "primary": "c"}},
        }
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=anth_sse.encode())
        )
    ) as hc:
        chunks = [
            c
            async for c in anth_adapter.stream(
                client=hc,
                provider=cfg_anth.providers["ant"],
                model=cfg_anth.models["c"],
                messages=[LlmMessage.text("user", "hi")],
            )
        ]
    assert chunks[-1].kind == "done" and chunks[-1].finish_reason == "max_tokens"
    assert chunks[-1].tool_calls and chunks[-1].tool_calls[0].arguments == {"_raw": '{"q": 1'}

    # 4. Anthropic tool -> user 连续同角色合并 + file data URI 剥离不双重包装 + chat_decision 非法浮点容错
    _, anth_merged = to_anthropic_messages(
        [
            LlmMessage.text("user", "q1"),
            LlmMessage(
                role="assistant",
                blocks=(LlmContentBlock(type="tool_call", call_id="c1", name="t", arguments={}),),
            ),
            LlmMessage(role="tool", blocks=(LlmContentBlock(type="tool_result", call_id="c1", name="t", content="r"),)),
            LlmMessage.text("user", "follow-up"),
        ]
    )
    assert [m["role"] for m in anth_merged] == ["user", "assistant", "user"]
    assert len(anth_merged[2]["content"]) == 2

    round_file = coerce_llm_message(
        {
            "role": "user",
            "content": [
                {"type": "file", "file": {"filename": "a.txt", "file_data": "data:text/plain;base64,SGVsbG8="}}
            ],
        }
    )
    assert round_file.blocks[0].base64 == "SGVsbG8=" and round_file.blocks[0].mime_type == "text/plain"
    wire_file = to_openai_completions_messages([round_file])[0]["content"][0]
    assert wire_file["file"]["file_data"] == "data:text/plain;base64,SGVsbG8="

    non_dict_tc = coerce_llm_message(
        {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "[1,2]"}}]}
    )
    assert non_dict_tc.blocks[0].arguments == {"_raw": "[1,2]"}

    class _StubChat:
        async def complete(self, *_args: Any, **_kwargs: Any) -> ChatResponse:
            return ChatResponse(content='{"q1":{"confidence":"bad"}}', model="c")

    dec_model = ModelSpec(
        id="dec",
        provider="ant",
        model_name="dec",
        kind="decision",
        api="chat-structured-decision",
        compat={"target_chat_model": "c"},
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))
    ) as dc_hc:
        dec_res = await ChatStructuredDecisionAdapter().decide(
            client=dc_hc,
            provider=cfg_anth.providers["ant"],
            model=dec_model,
            state="hi",
            questions={"q1": DecisionQuestion(type="noul", instructions="ok?")},
            router_resolver=lambda _id: _StubChat(),
        )
    assert dec_res.ok is False and dec_res.error_code == "DECISION_CHAT_INVALID_JSON"


async def test_m01_review_fixes_loopback_stream_mid_drop_and_503() -> None:
    """复审回归：首字吐出后中途失败绝不重试或切备选，以及真实 TCP loopback 流式 503 读体。"""
    from tidaltolabs.agent_llm import LlmError, parse_config_dict

    # 5. 首字吐出后中途失败绝不重试或切备选 + 真实 TCP loopback 流式错误读体
    seen_models: list[str] = []
    got_first = asyncio.Event()

    async def handle_tcp(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        raw = await reader.readuntil(b"\r\n\r\n")
        len_hdr = next((ln for ln in raw.decode().split("\r\n") if ln.lower().startswith("content-length:")), "")
        clen = int(len_hdr.split(":", 1)[1].strip()) if len_hdr else 0
        body_bytes = await reader.readexactly(clen)
        req_json = json.loads(body_bytes.decode())
        seen_models.append(str(req_json.get("model", "")))
        prompt = str(req_json["messages"][0]["content"])
        if "mid_drop" in prompt:
            payload = (
                b'data: {"choices":[{"delta":{"content":"hello world stream!"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"more"}}]}\n\n'
            )
            chunk_hdr = f"{len(payload):x}\r\n".encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
            writer.write(chunk_hdr + payload + b"\r\n")
            await writer.drain()
            await asyncio.wait_for(got_first.wait(), timeout=2.0)
            writer.close()
        else:
            err_body = b'{"error":{"message":"real tcp 503"}}'
            hdr = (
                "HTTP/1.1 503 Service Unavailable\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(err_body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode()
            writer.write(hdr)
            writer.write(err_body)
            await writer.drain()
            writer.close()

    server = await asyncio.start_server(handle_tcp, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    tcp_cfg = parse_config_dict(
        {
            "providers": {"tcp": {"id": "tcp", "base_url": f"http://127.0.0.1:{port}/v1"}},
            "models": {
                "p1": {"id": "p1", "provider": "tcp", "model_name": "m1", "kind": "chat", "api": "openai-completions"},
                "p2": {"id": "p2", "provider": "tcp", "model_name": "m2", "kind": "chat", "api": "openai-completions"},
            },
            "slots": {"chat.main": {"slot": "chat.main", "kind": "chat", "primary": "p1", "fallbacks": ["p2"]}},
        }
    )
    tcp_hc = httpx.AsyncClient(trust_env=False)
    tcp_router = LlmRouter(
        tcp_cfg,
        options=RouterOptions(http_client=tcp_hc, retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0.01)),
    )
    try:
        got_chunks: list[str] = []
        with pytest.raises((httpx.HTTPError, LlmError)):
            async for ch in tcp_router.chat("chat.main").stream([LlmMessage.text("user", "mid_drop")]):
                if ch.delta:
                    got_chunks.append(ch.delta)
                    got_first.set()
        assert "hello world stream!" in "".join(got_chunks)
        assert seen_models == ["m1"]

        with pytest.raises(LlmError, match="real tcp 503"):
            async for _ in tcp_router.chat("chat.main").stream([LlmMessage.text("user", "err_503")]):
                pass
    finally:
        await tcp_router.aclose()
        await tcp_hc.aclose()
        server.close()
        await server.wait_closed()


async def test_m01_review_fixes_round2_decision_judgment_and_reload_race() -> None:
    """第二轮复审回归：reload 竞态不污染 _owned_clients、run_judgment 透传 retry_policy 等。"""
    from tidaltolabs.agent_llm import (
        ChatResponse,
        ChatStructuredDecisionAdapter,
        DecisionQuestion,
        ModelSpec,
        parse_config_dict,
    )

    cfg_anth = parse_config_dict(
        {
            "providers": {"ant": {"id": "ant", "base_url": "http://mock.local"}},
            "models": {
                "c": {"id": "c", "provider": "ant", "model_name": "c", "kind": "chat", "api": "anthropic-messages"}
            },
            "slots": {"chat.main": {"slot": "chat.main", "kind": "chat", "primary": "c"}},
        }
    )
    dec_model = ModelSpec(
        id="dec",
        provider="ant",
        model_name="dec",
        kind="decision",
        api="chat-structured-decision",
        compat={"target_chat_model": "c"},
    )

    # 6. 第二轮复审回归：reload 竞态不污染 _owned_clients、run_judgment 透传 retry_policy 等
    from tidaltolabs.agent_llm.adapters.base import _parse_retry_after, parse_tool_arguments
    from tidaltolabs.agent_llm.types import DecisionResult

    assert _parse_retry_after(httpx.Response(429, headers={"Retry-After": "inf"})) is None
    assert parse_tool_arguments(0) == ({"_raw": "0"}, "0")
    assert parse_tool_arguments(False) == ({"_raw": "false"}, "false")

    with pytest.raises(ValueError):
        JudgmentSpec(
            name="bool_attempts",
            output="text",
            failure_policy="fail_closed",
            max_tokens=50,
            max_attempts=True,
        )

    # chat_decision 拒绝 {} / NaN / bool 置信度
    async def _check_bad_decision_payload(payload_text: str) -> DecisionResult:
        class _BadDecisionChat:
            async def complete(self, *_args: Any, **_kwargs: Any) -> ChatResponse:
                return ChatResponse(content=payload_text, usage=TokenUsage(prompt_tokens=3, completion_tokens=3))

        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))) as hc:
            return await ChatStructuredDecisionAdapter().decide(
                client=hc,
                provider=cfg_anth.providers["ant"],
                model=dec_model,
                state="check",
                questions={"q1": DecisionQuestion(type="noul", instructions="ok?")},
                router_resolver=lambda _id: _BadDecisionChat(),
            )

    for bad_json in (
        "{}",
        '{"q1":{"choice":"yes","confidence":"NaN"}}',
        '{"q1":{"choice":"yes","confidence":false}}',
    ):
        bad_res = await _check_bad_decision_payload(bad_json)
        assert bad_res.ok is False and bad_res.error_code == "DECISION_CHAT_INVALID_JSON"

    # run_judgment 外层按 spec.retry_policy 判断 is_retryable_error（503 不在 {429} 内应只尝试 1 次即中止）
    outer_hits = 0

    def _handler_503(_request: httpx.Request) -> httpx.Response:
        nonlocal outer_hits
        outer_hits += 1
        return httpx.Response(503, json={"error": {"message": "busy"}})

    router_503 = LlmRouter.from_dict(
        {
            "providers": {"p": {"id": "p", "base_url": "https://mock.local/v1"}},
            "models": {
                "m": {"id": "m", "provider": "p", "model_name": "m", "kind": "chat", "api": "openai-completions"}
            },
            "slots": {"chat.main": {"slot": "chat.main", "kind": "chat", "primary": "m"}},
        },
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler_503))),
    )
    try:
        spec_narrow = JudgmentSpec(
            name="narrow_retry",
            output="text",
            max_attempts=3,
            max_tokens=100,
            failure_policy="fail_closed",
            retry_policy=RetryPolicy(max_attempts=1, retry_status_codes=frozenset({429})),
        )
        res_narrow = await run_judgment(
            spec_narrow,
            lambda _a, _r: JudgmentInput("inst", [], "do"),
            router=router_503,
            slot="chat.main",
        )
        assert res_narrow.outcome == "failed" and outer_hits == 1
    finally:
        await router_503.aclose()

    # router.reload() 与重试竞态：旧 ProviderConfig 重试借用不回写污染新 _owned_clients
    cfg_v1 = parse_config_dict(
        {
            "providers": {"ds": {"id": "ds", "base_url": "https://old.example/v1", "timeout_ms": 1111}},
            "models": {
                "m": {"id": "m", "provider": "ds", "model_name": "m", "kind": "chat", "api": "openai-completions"}
            },
            "slots": {"chat.main": {"slot": "chat.main", "kind": "chat", "primary": "m"}},
        }
    )
    cfg_v2 = parse_config_dict(
        {
            "providers": {"ds": {"id": "ds", "base_url": "https://new.example/v1", "timeout_ms": 9999}},
            "models": {
                "m": {"id": "m", "provider": "ds", "model_name": "m", "kind": "chat", "api": "openai-completions"}
            },
            "slots": {"chat.main": {"slot": "chat.main", "kind": "chat", "primary": "m"}},
        }
    )
    race_router = LlmRouter(cfg_v1)
    try:
        old_p = cfg_v1.providers["ds"]
        await race_router.reload(cfg_v2)
        async with race_router._borrow_http_client(old_p) as borrowed:
            assert borrowed.timeout.read == pytest.approx(1.111)
            assert "ds" not in race_router._owned_clients
        # 退出借用后临时客户端已关闭并移出退役池
        assert len(race_router._retired_clients) == 0
        # 后续请求用新配置应拿到 9.999 超时
        new_p = race_router.config.providers["ds"]
        async with race_router._borrow_http_client(new_p) as fresh_c:
            assert fresh_c.timeout.read == pytest.approx(9.999)
    finally:
        await race_router.aclose()


async def test_run_judgment_duck_typed_router_defense_and_disable_retry_probe() -> None:
    """验证 run_judgment 兼容无 retry_policy/resolve_capability 的鸭子类型桥接并自动透传 disable_retry。"""
    from tidaltolabs.agent_llm import SupportsJudgmentRouter

    seen_disable_flags: list[bool | None] = []
    calls = 0

    class _CustomChatClient:
        async def complete(
            self,
            _messages: Any,
            *,
            tools: Any = None,
            options: Any = None,
            disable_retry: bool = False,
        ) -> ChatResponse:
            nonlocal calls
            _ = (tools, options)
            calls += 1
            seen_disable_flags.append(disable_retry)
            if calls == 1:
                raise RuntimeError("transient duck error")
            return ChatResponse(content="OK")

    class _MinimalBridgeRouter:
        # 故意不实现 retry_policy 与 resolve_capability
        def chat(self, slot: str = "chat.main") -> _CustomChatClient:
            _ = slot
            return _CustomChatClient()

    bridge = _MinimalBridgeRouter()
    assert isinstance(bridge, SupportsJudgmentRouter)
    res = await run_judgment(
        JudgmentSpec(name="duck_probe", output="text", max_attempts=2, failure_policy="fail_closed", max_tokens=64),
        lambda _a, _r: JudgmentInput("inst", [], "do"),
        router=bridge,
        sleep_fn=lambda _s: asyncio.sleep(0),
    )
    # 无 retry_policy 时 RuntimeError 不在默认可重试异常内，直接 fail-closed 返回且绝不抛出 AttributeError
    assert res.outcome == "failed" and res.error == "exception"
    assert isinstance(res.exception, RuntimeError)
    assert seen_disable_flags == [True]

    # 对不可重试异常覆盖外层 429 重试与成功分支（使用 httpx.HTTPStatusError 429，无 retry_policy 属性）
    calls_429 = 0

    class _RateLimitClient:
        async def complete(
            self,
            _messages: Any,
            *,
            tools: Any = None,
            options: Any = None,
            disable_retry: bool = False,
        ) -> ChatResponse:
            nonlocal calls_429
            _ = (tools, options)
            seen_disable_flags.append(disable_retry)
            calls_429 += 1
            if calls_429 == 1:
                req = httpx.Request("POST", "https://mock.local")
                raise httpx.HTTPStatusError("429", request=req, response=httpx.Response(429, request=req))
            return ChatResponse(content="DONE")

    class _RateLimitBridge:
        def chat(self, slot: str = "chat.main") -> _RateLimitClient:
            _ = slot
            return _RateLimitClient()

    res_429 = await run_judgment(
        JudgmentSpec(name="duck_429", output="text", max_attempts=2, failure_policy="fail_open", max_tokens=64),
        lambda _a, _r: JudgmentInput("inst", [], "do"),
        router=_RateLimitBridge(),
        model_id="custom/model",
        sleep_fn=lambda _s: asyncio.sleep(0),
    )
    assert res_429.outcome == "ok" and res_429.value == "DONE" and calls_429 == 2
    assert seen_disable_flags == [True, True, True]


@pytest.mark.asyncio
async def test_probe_context_window_locale_en_and_zh() -> None:
    """验证 build_window_probe_messages 与 probe_context_window 支持 locale='en'（默认）与 'zh' 透传。"""
    # 直接校验两种 locale 输出
    en_default = build_window_probe_messages(100, "HEAD_EN_1", "MID_EN_2")[0].plain_text()
    en_explicit = build_window_probe_messages(100, "HEAD_EN_1", "MID_EN_2", locale="en")[0].plain_text()
    assert en_default == en_explicit
    assert "Memorize two tokens." in en_default
    assert "HEAD_EN_1" in en_default
    assert "[MIDDLE_TOKEN: MID_EN_2]" in en_default
    assert "separated by a comma" in en_default

    zh_prompt = build_window_probe_messages(100, "HEAD_ZH_1", "MID_ZH_2", locale="zh")[0].plain_text()
    assert "请记住两个口令" in zh_prompt
    assert "HEAD_ZH_1" in zh_prompt
    assert "[MIDDLE_TOKEN: MID_ZH_2]" in zh_prompt
    assert "用英文逗号分隔" in zh_prompt
    assert "Memorize two tokens." not in zh_prompt

    # 校验 probe_context_window 分别透传默认 en 与显式 zh
    seen_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        seen_prompts.append(prompt)
        if "HEAD_TOKEN）是：" in prompt:
            head_line = [ln for ln in prompt.splitlines() if "HEAD_TOKEN）是：" in ln][0]
            head_secret = head_line.split("HEAD_TOKEN）是：")[1].split("。")[0].strip()
        else:
            head_line = [ln for ln in prompt.splitlines() if "HEAD_TOKEN) is:" in ln][0]
            head_secret = head_line.split("HEAD_TOKEN) is:")[1].split(".")[0].strip()
        mid_line = [ln for ln in prompt.splitlines() if ln.startswith("[MIDDLE_TOKEN:")][0]
        mid_secret = mid_line.split("[MIDDLE_TOKEN:")[1].rstrip("]").strip()
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": f"{head_secret},{mid_secret}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 8},
            },
        )

    router_l = LlmRouter.from_dict(
        _router_cfg(),
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))),
    )
    try:
        rep_en = await probe_context_window(router_l, slot="chat.main", sizes=(100,), seed="loc-en")
        rep_zh = await probe_context_window(router_l, slot="chat.main", sizes=(100,), seed="loc-zh", locale="zh")
        assert rep_en.probes[0].recalled is True
        assert rep_zh.probes[0].recalled is True
        assert len(seen_prompts) == 2
        assert "Memorize two tokens." in seen_prompts[0]
        assert "请记住两个口令" in seen_prompts[1]
        assert "[MIDDLE_TOKEN:" in seen_prompts[1]
    finally:
        await router_l.aclose()
