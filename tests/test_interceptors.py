"""LlmCallInterceptor 生命周期、异常隔离、流式中止、取消透传与嵌套 parent_call_id 单元测试。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any, cast

import httpx
import pytest

from tidaltolabs.agent_llm import (
    AuthConfig,
    DecisionQuestion,
    LlmCallContext,
    LlmCallOutcome,
    LlmError,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RetryPolicy,
    RouterOptions,
    SlotBinding,
)


class _RecordingInterceptor:
    """记录全部同步/异步调用事件与顺序的测试拦截器。"""

    def __init__(self, name: str, log: list[tuple[str, str, Any]]) -> None:
        self.name = name
        self.log = log

    async def on_before_call(self, ctx: LlmCallContext) -> None:
        self.log.append((self.name, "before", ctx))

    async def on_after_call(self, ctx: LlmCallContext, outcome: LlmCallOutcome) -> None:
        self.log.append((self.name, "after", (ctx, outcome)))

    async def on_error(self, ctx: LlmCallContext, exc: BaseException, outcome: LlmCallOutcome) -> None:
        self.log.append((self.name, "error", (ctx, exc, outcome)))


class _PartialSyncInterceptor:
    """仅实现同步 on_before_call 的部分钩子拦截器。"""

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def on_before_call(self, ctx: LlmCallContext) -> None:
        self.calls.append(f"{ctx.operation}:{ctx.attempt}:{ctx.chain_index}")


class _BoomInterceptor:
    """按配置在指定钩子抛出异常的拦截器。"""

    def __init__(self, hook: str, msg: str = "interceptor boom") -> None:
        self.hook = hook
        self.msg = msg

    def on_before_call(self, ctx: LlmCallContext) -> None:
        _ = ctx
        if self.hook == "before":
            raise RuntimeError(self.msg)

    async def on_after_call(self, ctx: LlmCallContext, outcome: LlmCallOutcome) -> None:
        _ = (ctx, outcome)
        if self.hook == "after":
            raise RuntimeError(self.msg)

    def on_error(self, ctx: LlmCallContext, exc: BaseException, outcome: LlmCallOutcome) -> None:
        _ = (ctx, exc, outcome)
        if self.hook == "error":
            raise RuntimeError(self.msg)


def _make_multi_kind_config() -> LlmKitConfig:
    return LlmKitConfig(
        providers={
            "p1": ProviderConfig(
                id="p1",
                base_url="http://llm.local/v1",
                auth=AuthConfig(type="bearer", token="secret-tok"),
            )
        },
        models={
            "p1/chat1": ModelSpec(
                id="p1/chat1", provider="p1", model_name="m-chat-1", kind="chat", api="openai-completions"
            ),
            "p1/chat2": ModelSpec(
                id="p1/chat2", provider="p1", model_name="m-chat-2", kind="chat", api="openai-completions"
            ),
            "p1/dec-bridge": ModelSpec(
                id="p1/dec-bridge",
                provider="p1",
                model_name="dec-bridge",
                kind="decision",
                api="chat-structured-decision",
                compat={"target_chat_model": "p1/chat1"},
            ),
            "p1/emb": ModelSpec(
                id="p1/emb", provider="p1", model_name="m-emb", kind="embedding", api="openai-embeddings"
            ),
            "p1/rr": ModelSpec(
                id="p1/rr", provider="p1", model_name="m-rr", kind="rerank", api="cohere-rerank"
            ),
        },
        slots={
            "chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p1/chat1", fallbacks=("p1/chat2",)),
            "decision.default": SlotBinding(
                slot="decision.default", kind="decision", primary="p1/dec-bridge", fail_open=True
            ),
            "embedding.default": SlotBinding(slot="embedding.default", kind="embedding", primary="p1/emb"),
            "rerank.default": SlotBinding(slot="rerank.default", kind="rerank", primary="p1/rr", fail_open=True),
        },
    )


async def test_interceptor_onion_order_partial_sync_and_four_kinds() -> None:
    """验证洋葱逆序、同步部分钩子兼容、四类客户端覆盖与 fallback_used/parent_call_id。"""
    events: list[tuple[str, str, Any]] = []
    partial_calls: list[str] = []
    chat_attempts = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            if body["model"] == "m-chat-1":
                chat_attempts["n"] += 1
                if chat_attempts["n"] == 1:
                    return httpx.Response(503, json={"error": "busy"})
                # 兼容 decision 桥接调用与普通对话调用
                user_text = str(body["messages"][-1]["content"])
                if "Questions" in user_text:
                    content = json.dumps({"ok_q": {"noul": 0.9, "confidence": 0.95}})
                else:
                    content = "hello"
                return httpx.Response(
                    200,
                    json={
                        "model": "m-chat-1-real",
                        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                            "prompt_tokens_details": {"cached_tokens": 4},
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "model": "m-chat-2",
                    "choices": [{"finish_reason": "stop", "message": {"content": "fb"}}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
                },
            )
        if req.url.path == "/v1/embeddings":
            return httpx.Response(
                200,
                json={
                    "model": "m-emb",
                    "data": [{"index": 0, "embedding": [0.1, 0.2]}],
                    "usage": {"prompt_tokens": 3, "total_tokens": 3},
                },
            )
        if req.url.path == "/v1/rerank":
            return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]})
        return httpx.Response(404)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    i1 = _RecordingInterceptor("i1", events)
    i2 = _RecordingInterceptor("i2", events)
    i3 = _PartialSyncInterceptor(partial_calls)
    router = LlmRouter(
        _make_multi_kind_config(),
        options=RouterOptions(
            http_client=http,
            interceptors=[i1, i2, i3],  # type: ignore[list-item]
            retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0.0, max_delay_seconds=0.0),
        ),
    )
    assert router.interceptors == (i1, i2, i3)

    # 1. chat.complete：第 1 次 503 触发 error，第 2 次重试成功触发 after
    resp = await router.chat("chat.main").complete([LlmMessage.text("user", "hi")])
    assert resp.content == "hello"
    seq = [(n, k) for n, k, _ in events]
    assert seq == [
        ("i1", "before"),
        ("i2", "before"),
        ("i2", "error"),
        ("i1", "error"),
        ("i1", "before"),
        ("i2", "before"),
        ("i2", "after"),
        ("i1", "after"),
    ]
    ctx_ok, outcome_ok = events[7][2]
    assert ctx_ok.attempt == 2 and ctx_ok.chain_index == 0 and ctx_ok.slot == "chat.main"
    assert outcome_ok.ok is True and outcome_ok.cached_tokens == 4 and outcome_ok.model == "m-chat-1-real"
    assert outcome_ok.raw_result is resp and outcome_ok.fallback_used is False

    # 2. decision.default 经 ChatStructuredDecisionAdapter 二次调 chat_by_model，验证 parent_call_id 串联
    events.clear()
    dec = await router.decision("decision.default").decide(
        {"k": 1},
        {"ok_q": DecisionQuestion(type="noul", instructions="是否正常")},
    )
    assert dec.ok is True
    i1_befores = [data for n, k, data in events if n == "i1" and k == "before"]
    assert len(i1_befores) == 2
    outer_ctx, inner_ctx = i1_befores[0], i1_befores[1]
    assert outer_ctx.kind == "decision" and outer_ctx.parent_call_id is None
    assert inner_ctx.kind == "chat" and inner_ctx.slot is None
    assert inner_ctx.parent_call_id == outer_ctx.call_id

    # 3. embedding 与 rerank 均触发拦截器
    events.clear()
    emb = await router.embedding("embedding.default").embed(["a"])
    rr = await router.rerank("rerank.default").rerank("q", ["doc"])
    assert emb.ok is True and rr.ok is True
    ops = [data.operation for n, k, data in events if n == "i1" and k == "before"]
    assert ops == ["embed", "rerank"]
    assert partial_calls == ["complete:1:0", "complete:2:0", "decide:1:0", "complete:1:0", "embed:1:0", "rerank:1:0"]

    await router.aclose()
    await http.aclose()


async def test_interceptor_stream_normal_early_break_and_zero_fast_path() -> None:
    """验证流式正常完成记录 ttft_ms/usage、提前 break/aclose 标记 aborted=True 以及零拦截器快路径。"""
    sse_payload = (
        'data: {"model":"m-stream","choices":[{"delta":{"content":"A"}}]}\n\n'
        'data: {"model":"m-stream","choices":[{"delta":{"content":"B"}}]}\n\n'
        'data: {"model":"m-stream","choices":[{"delta":{},"finish_reason":"stop"}],'
        '"usage":{"prompt_tokens":6,"completion_tokens":2,"total_tokens":8,"prompt_tokens_details":{"cached_tokens":3}}}\n\n'
    )

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_payload)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    # 零拦截器快路径
    r_fast = LlmRouter(_make_multi_kind_config(), options=RouterOptions(http_client=http))
    assert r_fast.interceptors == ()
    fast_chunks = [c async for c in r_fast.chat("chat.main").stream([LlmMessage.text("user", "hi")])]
    assert "".join(c.delta for c in fast_chunks if c.kind == "content_delta") == "AB"
    await r_fast.aclose()

    # 正常流式完成
    events: list[tuple[str, str, Any]] = []
    router = LlmRouter(
        _make_multi_kind_config(),
        options=RouterOptions(http_client=http, interceptors=[_RecordingInterceptor("rec", events)]),
    )
    chunks = [c async for c in router.chat("chat.main").stream([LlmMessage.text("user", "hi")])]
    assert "".join(c.delta for c in chunks if c.kind == "content_delta") == "AB"
    _, after_outcome = [data for _, k, data in events if k == "after"][0]
    assert after_outcome.ok is True and after_outcome.aborted is False
    assert after_outcome.ttft_ms is not None and after_outcome.ttft_ms >= 0
    assert after_outcome.cached_tokens == 3 and after_outcome.finish_reason == "stop"
    assert after_outcome.model == "m-stream"

    # 提前 break + aclose 触发 aborted=True
    events.clear()
    gen = router.chat("chat.main").stream([LlmMessage.text("user", "hi")])
    first = await gen.__anext__()
    assert first.kind == "content_delta"
    await cast(AsyncGenerator[Any, None], gen).aclose()
    _, aborted_outcome = [data for _, k, data in events if k == "after"][0]
    assert aborted_outcome.ok is False and aborted_outcome.aborted is True and aborted_outcome.cancelled is False
    assert aborted_outcome.ttft_ms is not None

    await router.aclose()
    await http.aclose()


async def test_interceptor_cancelled_error_and_error_policy_isolation() -> None:
    """验证 CancelledError 原样抛出并记 cancelled=True，以及 interceptor_error_policy 的 log/raise 行为。"""
    started = asyncio.Event()

    async def slow_handler(_req: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(5)
        return httpx.Response(200, json={"choices": [{"message": {"content": "late"}}]})

    # 1. CancelledError
    events: list[tuple[str, str, Any]] = []
    http_slow = httpx.AsyncClient(transport=httpx.MockTransport(slow_handler))
    r_cancel = LlmRouter(
        _make_multi_kind_config(),
        options=RouterOptions(http_client=http_slow, interceptors=[_RecordingInterceptor("rec", events)]),
    )
    task = asyncio.create_task(r_cancel.chat("chat.main").complete([LlmMessage.text("user", "wait")]))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    _, exc, outcome = [data for _, k, data in events if k == "error"][0]
    assert isinstance(exc, asyncio.CancelledError)
    assert outcome.cancelled is True and outcome.ok is False and outcome.error_code == "CANCELLED"
    await r_cancel.aclose()
    await http_slow.aclose()

    # 2. interceptor_error_policy="log" 默认隔离异常
    def ok_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"model": "m-chat-1", "choices": [{"finish_reason": "stop", "message": {"content": "safe"}}]},
        )

    http_ok = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))
    r_log = LlmRouter(
        _make_multi_kind_config(),
        options=RouterOptions(
            http_client=http_ok,
            interceptors=[_BoomInterceptor("before"), _BoomInterceptor("after")],
            interceptor_error_policy="log",
        ),
    )
    resp = await r_log.chat("chat.main").complete([LlmMessage.text("user", "hi")])
    assert resp.content == "safe"
    await r_log.aclose()

    # 3. interceptor_error_policy="raise" 向上抛出（且不伪装为上游失败触发重试）
    call_count = 0

    def count_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]})

    http_cnt = httpx.AsyncClient(transport=httpx.MockTransport(count_handler))
    r_raise = LlmRouter(
        _make_multi_kind_config(),
        options=RouterOptions(
            http_client=http_cnt,
            interceptors=[_BoomInterceptor("before", "bad before")],
            interceptor_error_policy="raise",
            retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.0, max_delay_seconds=0.0),
        ),
    )
    with pytest.raises(RuntimeError, match="bad before"):
        await r_raise.chat("chat.main").complete([LlmMessage.text("user", "hi")])
    assert call_count == 0
    await r_raise.aclose()
    await http_cnt.aclose()
    await http_ok.aclose()


async def test_interceptor_fallback_used_and_invalid_policy_validation() -> None:
    """验证降级链切换至 fallback 模型时 fallback_used=True，且非法 interceptor_error_policy 抛 ValueError。"""
    with pytest.raises(ValueError, match="interceptor_error_policy"):
        RouterOptions(interceptor_error_policy="ignore")  # type: ignore[arg-type]

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["model"] == "m-chat-1":
            return httpx.Response(400, json={"error": {"message": "bad request"}})
        return httpx.Response(
            200,
            json={"model": "m-chat-2", "choices": [{"finish_reason": "stop", "message": {"content": "fb-ok"}}]},
        )

    events: list[tuple[str, str, Any]] = []
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        _make_multi_kind_config(),
        options=RouterOptions(http_client=http, interceptors=[_RecordingInterceptor("rec", events)]),
    )
    resp = await router.chat("chat.main").complete([LlmMessage.text("user", "hi")])
    assert resp.content == "fb-ok"
    _, err_exc, err_outcome = [data for _, k, data in events if k == "error"][0]
    assert isinstance(err_exc, LlmError) and err_outcome.fallback_used is False
    ok_ctx, ok_outcome = [data for _, k, data in events if k == "after"][0]
    assert ok_ctx.chain_index == 1 and ok_outcome.fallback_used is True and ok_outcome.model == "m-chat-2"
    await router.aclose()
    await http.aclose()


async def test_stream_abort_resets_call_id_before_after_hook_and_no_leak() -> None:
    """验证流中止时 on_after_call 内 CURRENT_CALL_ID 已恢复，且 raise 策略下绝不泄漏。"""
    from tidaltolabs.agent_llm.interceptors import get_current_call_id

    sse_payload = (
        'data: {"model":"m-stream","choices":[{"delta":{"content":"A"}}]}\n\n'
        'data: {"model":"m-stream","choices":[{"delta":{"content":"B"}}]}\n\n'
    )

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_payload)

    seen_call_ids: list[str | None] = []

    class _CheckAndRaiseOnAbort:
        def on_after_call(self, ctx: LlmCallContext, outcome: LlmCallOutcome) -> None:
            _ = ctx
            assert outcome.aborted is True
            seen_call_ids.append(get_current_call_id())
            raise RuntimeError("abort hook boom")

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        _make_multi_kind_config(),
        options=RouterOptions(
            http_client=http,
            interceptors=[_CheckAndRaiseOnAbort()],  # type: ignore[list-item]
            interceptor_error_policy="raise",
        ),
    )
    gen = router.chat("chat.main").stream([LlmMessage.text("user", "hi")])
    _ = await gen.__anext__()
    with pytest.raises(RuntimeError, match="abort hook boom"):
        await cast(AsyncGenerator[Any, None], gen).aclose()
    assert seen_call_ids == [None]
    assert get_current_call_id() is None
    await router.aclose()
    await http.aclose()


async def test_stream_non_exception_base_exception_triggers_on_error_not_aborted() -> None:
    """验证流式遭遇非 Exception 的 BaseException 时触发 on_error 并原样 raise，不误报 aborted。"""
    from tidaltolabs.agent_llm.interceptors import get_current_call_id

    class _CustomFatalBase(BaseException):
        pass

    class _FatalAdapter:
        async def stream(self, **_kwargs: Any) -> Any:
            if False:
                yield None
            raise _CustomFatalBase("fatal base")

        async def complete(self, **_kwargs: Any) -> Any:
            raise NotImplementedError

    from tidaltolabs.agent_llm import WireApiRegistry

    reg = WireApiRegistry()
    reg.register_chat("openai-completions", _FatalAdapter())
    events: list[tuple[str, str, Any]] = []
    router = LlmRouter(
        _make_multi_kind_config(),
        options=RouterOptions(wire_registry=reg, interceptors=[_RecordingInterceptor("rec", events)]),
    )
    with pytest.raises(_CustomFatalBase, match="fatal base"):
        async for _ in router.chat("chat.main").stream([LlmMessage.text("user", "hi")]):
            pass
    assert [(n, k) for n, k, _ in events] == [("rec", "before"), ("rec", "error")]
    _, exc, outcome = events[1][2]
    assert isinstance(exc, _CustomFatalBase) and outcome.ok is False and outcome.aborted is False
    assert get_current_call_id() is None
    await router.aclose()


async def test_stream_does_not_leak_call_id_into_loop_body_or_interleaved_streams() -> None:
    """验证 stream 绝不跨 yield 持有 CURRENT_CALL_ID：循环体侧调与双流交错均零污染。"""
    from tidaltolabs.agent_llm.interceptors import get_current_call_id

    sse_payload = (
        'data: {"model":"m-chat-1","choices":[{"delta":{"content":"A"}}]}\n\n'
        'data: {"model":"m-chat-1","choices":[{"delta":{"content":"B"}}]}\n\n'
        'data: {"model":"m-chat-1","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
    )

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_payload)
        return httpx.Response(
            200,
            json={"model": "m-chat-1", "choices": [{"finish_reason": "stop", "message": {"content": "side"}}]},
        )

    events: list[tuple[str, str, Any]] = []
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        _make_multi_kind_config(),
        options=RouterOptions(http_client=http, interceptors=[_RecordingInterceptor("rec", events)]),
    )

    # (a) stream 循环体内侧调 complete，s2.parent_call_id 必须为 None
    side_called = False
    async for ch in router.chat("chat.main").stream([LlmMessage.text("user", "s1")]):
        assert get_current_call_id() is None
        if not side_called and ch.kind == "content_delta":
            side_called = True
            resp = await router.chat_by_model("p1/chat2").complete([LlmMessage.text("user", "s2")])
            assert resp.content == "side"
    befores = [data for _, k, data in events if k == "before"]
    assert len(befores) == 2
    assert befores[0].operation == "stream" and befores[0].parent_call_id is None
    assert befores[1].operation == "complete" and befores[1].parent_call_id is None
    assert get_current_call_id() is None

    # (b) 同协程双流交错推进：anext(s1) -> anext(s2) -> 耗尽 s1 -> 耗尽 s2
    events.clear()
    s1 = router.chat("chat.main").stream([LlmMessage.text("user", "s1")])
    s2 = router.chat_by_model("p1/chat2").stream([LlmMessage.text("user", "s2")])
    assert (await s1.__anext__()).delta == "A"
    assert get_current_call_id() is None
    assert (await s2.__anext__()).delta == "A"
    assert get_current_call_id() is None
    async for _ in s1:
        assert get_current_call_id() is None
    assert get_current_call_id() is None
    async for _ in s2:
        assert get_current_call_id() is None
    assert get_current_call_id() is None

    interleaved_befores = [data for _, k, data in events if k == "before"]
    assert len(interleaved_befores) == 2
    assert all(ctx.parent_call_id is None for ctx in interleaved_befores)
    assert interleaved_befores[0].call_id != interleaved_befores[1].call_id
    await router.aclose()
    await http.aclose()


async def test_stream_early_exit_calls_underlying_raw_iter_aclose() -> None:
    """验证无论有无拦截器，流式提前 break/aclose 均显式关闭底层迭代器且零 RuntimeError。"""
    from tidaltolabs.agent_llm import ChatStreamChunk, WireApiRegistry

    closed_count = 0

    class _TrackingStreamAdapter:
        async def stream(self, **_kwargs: Any) -> Any:
            nonlocal closed_count
            try:
                yield ChatStreamChunk(kind="content_delta", delta="1")
                yield ChatStreamChunk(kind="content_delta", delta="2")
            finally:
                closed_count += 1

        async def complete(self, **_kwargs: Any) -> Any:
            raise NotImplementedError

    reg = WireApiRegistry()
    reg.register_chat("openai-completions", _TrackingStreamAdapter())

    # 1. 有拦截器路径
    events: list[tuple[str, str, Any]] = []
    r1 = LlmRouter(
        _make_multi_kind_config(),
        options=RouterOptions(wire_registry=reg, interceptors=[_RecordingInterceptor("rec", events)]),
    )
    gen1 = r1.chat("chat.main").stream([LlmMessage.text("user", "hi")])
    assert (await gen1.__anext__()).delta == "1"
    await cast(AsyncGenerator[Any, None], gen1).aclose()
    assert closed_count == 1
    assert any(k == "after" and data[1].aborted is True for _, k, data in events)
    await r1.aclose()

    # 2. 零拦截器快路径
    r2 = LlmRouter(_make_multi_kind_config(), options=RouterOptions(wire_registry=reg))
    gen2 = r2.chat("chat.main").stream([LlmMessage.text("user", "hi")])
    assert (await gen2.__anext__()).delta == "1"
    await cast(AsyncGenerator[Any, None], gen2).aclose()
    assert closed_count == 2
    await r2.aclose()


async def test_complete_and_decide_non_exception_base_exception_dispatches_error() -> None:
    """验证 _run_chain_with_retry 与 _run_failover_slot 对非 Exception 的 BaseException 触发 on_error 后原样重抛。"""
    from tidaltolabs.agent_llm import WireApiRegistry

    class _FatalCompleteBase(BaseException):
        pass

    class _FatalDecideBase(BaseException):
        pass

    class _FatalChatAdapter:
        async def stream(self, **_kwargs: Any) -> Any:
            if False:
                yield None

        async def complete(self, **_kwargs: Any) -> Any:
            raise _FatalCompleteBase("fatal complete")

    class _FatalDecisionAdapter:
        async def decide(self, **_kwargs: Any) -> Any:
            raise _FatalDecideBase("fatal decide")

    reg = WireApiRegistry()
    reg.register_chat("openai-completions", _FatalChatAdapter())
    reg.register_decision("chat-structured-decision", _FatalDecisionAdapter())
    events: list[tuple[str, str, Any]] = []
    router = LlmRouter(
        _make_multi_kind_config(),
        options=RouterOptions(wire_registry=reg, interceptors=[_RecordingInterceptor("rec", events)]),
    )
    with pytest.raises(_FatalCompleteBase, match="fatal complete"):
        await router.chat("chat.main").complete([LlmMessage.text("user", "hi")])
    assert [(n, k) for n, k, _ in events] == [("rec", "before"), ("rec", "error")]
    assert isinstance(events[1][2][1], _FatalCompleteBase)

    events.clear()
    with pytest.raises(_FatalDecideBase, match="fatal decide"):
        await router.decision("decision.default").decide(
            {"x": 1},
            {"q": DecisionQuestion(type="noul", instructions="ok?")},
        )
    assert [(n, k) for n, k, _ in events] == [("rec", "before"), ("rec", "error")]
    assert isinstance(events[1][2][1], _FatalDecideBase)
    await router.aclose()
