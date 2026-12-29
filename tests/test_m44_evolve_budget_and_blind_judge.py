"""M44b 单元测试与 Hypothesis 属性测试：EvolveBudgetGuard 与匿名盲选洗牌辅助。"""

from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tidaltolabs.agent_llm import (
    BudgetExceededError,
    BudgetSnapshot,
    EvolveBudgetGuard,
    JudgmentInput,
    LlmError,
    LlmRouter,
    RetryPolicy,
    RouterOptions,
    TokenUsage,
    build_blind_judgment_spec,
    deterministic_shuffle_candidates,
    is_retryable_error,
    run_judgment,
)


def _router_cfg() -> dict[str, Any]:
    """构造离线 Mock 路由配置。"""
    return {
        "providers": {
            "ds": {"api_type": "openai-completions", "base_url": "https://api.example.com/v1", "api_key": "sk-test"}
        },
        "models": {
            "m1": {
                "provider": "ds",
                "model_name": "test-model",
                "kind": "chat",
                "api": "openai-completions",
            }
        },
        "slots": {"chat.main": {"primary": "m1", "kind": "chat"}},
    }


def test_budget_guard_basic_and_dimensions() -> None:
    """验证 tokens/usd/calls 三维度累加、不可变快照与超限熔断异常。"""
    guard = EvolveBudgetGuard(max_tokens=100, max_usd=1.0, max_calls=3)
    s0 = guard.snapshot()
    assert s0 == BudgetSnapshot(
        tokens_used=0,
        cost_usd=0.0,
        calls_used=0,
        max_tokens=100,
        max_usd=1.0,
        max_calls=3,
        exceeded_dimension=None,
    )
    assert s0.is_exceeded is False

    # TokenUsage 未显式传 total_tokens 时自动回落 prompt + completion
    s1 = guard.record(TokenUsage(prompt_tokens=30, completion_tokens=20), cost_usd=0.4)
    assert s1.tokens_used == 50
    assert s1.cost_usd == pytest.approx(0.4)
    assert s1.calls_used == 1

    # 精确触达上限不熔断
    s2 = guard.record({"total_tokens": 50, "cost_usd": 0.6, "calls": 2})
    assert s2.tokens_used == 100
    assert s2.cost_usd == pytest.approx(1.0)
    assert s2.calls_used == 3

    # 再增加任意正值触发熔断且不可重试
    with pytest.raises(BudgetExceededError) as exc_info:
        guard.record(1)
    err = exc_info.value
    assert isinstance(err, LlmError)
    assert err.error_code == "BUDGET_EXCEEDED"
    assert err.retryable is False
    assert is_retryable_error(err, policy=RetryPolicy(max_attempts=3)) is False
    assert err.snapshot.exceeded_dimension == "tokens"
    assert err.snapshot.is_exceeded is True
    assert err.snapshot.tokens_used == 101
    assert guard.snapshot() == err.snapshot

    # 熔断状态锁存：后续空记录仍抛出 BudgetExceededError 并保持首个超限维度
    with pytest.raises(BudgetExceededError) as exc_info2:
        guard.record(0, cost_usd=0.0, calls=0)
    assert exc_info2.value.snapshot.exceeded_dimension == "tokens"

    # 单独验证 usd 与 calls 维度触发
    usd_guard = EvolveBudgetGuard(max_usd=0.5)
    with pytest.raises(BudgetExceededError) as usd_err:
        usd_guard.record(TokenUsage(total_tokens=10), cost_usd=0.51)
    assert usd_err.value.snapshot.exceeded_dimension == "usd"

    calls_guard = EvolveBudgetGuard(max_calls=1)
    calls_guard.record(TokenUsage(total_tokens=5))
    with pytest.raises(BudgetExceededError) as calls_err:
        calls_guard.record()
    assert calls_err.value.snapshot.exceeded_dimension == "calls"

    # 不设上限（全 None）时持续放行
    unlimited = EvolveBudgetGuard()
    s_unlim = unlimited.record({"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 0}, cost_usd=99.0)
    assert s_unlim.tokens_used == 1500
    assert s_unlim.cost_usd == pytest.approx(99.0)
    assert s_unlim.is_exceeded is False


def test_budget_guard_zero_budget_and_validation() -> None:
    """验证零预算立即熔断与非法入参拒绝。"""
    with pytest.raises(BudgetExceededError) as e_tok:
        EvolveBudgetGuard(max_tokens=0).record(1)
    assert e_tok.value.snapshot.exceeded_dimension == "tokens"

    with pytest.raises(BudgetExceededError) as e_usd:
        EvolveBudgetGuard(max_usd=0.0).record(cost_usd=0.0001)
    assert e_usd.value.snapshot.exceeded_dimension == "usd"

    with pytest.raises(BudgetExceededError) as e_call:
        EvolveBudgetGuard(max_calls=0).record()
    assert e_call.value.snapshot.exceeded_dimension == "calls"

    # 非法上限与增量
    for bad_kw in (
        {"max_tokens": -1},
        {"max_tokens": True},
        {"max_usd": -0.1},
        {"max_usd": float("nan")},
        {"max_usd": float("inf")},
        {"max_calls": -2},
        {"max_calls": False},
    ):
        with pytest.raises(ValueError):
            EvolveBudgetGuard(**bad_kw)

    guard = EvolveBudgetGuard(max_tokens=10)
    with pytest.raises(TypeError):
        guard.record("not-a-usage")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        guard.record(True)
    with pytest.raises(ValueError):
        guard.record(-5)
    with pytest.raises(ValueError):
        guard.record(cost_usd=float("nan"))
    with pytest.raises(ValueError):
        guard.record(calls=-1)
    # Mapping 分支即使 total_tokens > 0，也必须严格拒绝非法 prompt_tokens / completion_tokens
    with pytest.raises(ValueError):
        guard.record({"prompt_tokens": -1, "completion_tokens": 0, "total_tokens": 10})
    with pytest.raises(ValueError):
        guard.record({"prompt_tokens": 0, "completion_tokens": True, "total_tokens": 10})


def test_budget_guard_rejects_underreported_total_tokens() -> None:
    """回归 R08 P2-9：total_tokens 小于 prompt + completion 时按较大值计费并触发熔断。"""
    obj_guard = EvolveBudgetGuard(max_tokens=100)
    with pytest.raises(BudgetExceededError) as obj_exc:
        obj_guard.record(TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1))
    assert obj_exc.value.snapshot.exceeded_dimension == "tokens"
    assert obj_exc.value.snapshot.tokens_used == 1500
    assert obj_exc.value.snapshot.is_exceeded is True

    map_guard = EvolveBudgetGuard(max_tokens=100)
    with pytest.raises(BudgetExceededError) as map_exc:
        map_guard.record({"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1})
    assert map_exc.value.snapshot.exceeded_dimension == "tokens"
    assert map_exc.value.snapshot.tokens_used == 1500
    assert map_exc.value.snapshot.is_exceeded is True

    # 当 total_tokens 大于 prompt + completion（如包含额外计费 token）时仍取 total_tokens
    high_total_guard = EvolveBudgetGuard(max_tokens=2000)
    snap_obj = high_total_guard.record(TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=200))
    assert snap_obj.tokens_used == 200
    snap_map = high_total_guard.record({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 300})
    assert snap_map.tokens_used == 500


def test_budget_guard_token_breakdown_and_validation() -> None:
    """验证 prompt/completion/cached/reasoning 细项准确累加，裸 int 归零，且拒绝 bool/负数细项。"""
    guard = EvolveBudgetGuard(max_tokens=5000)
    s0 = guard.snapshot()
    assert (s0.prompt_tokens, s0.completion_tokens, s0.cached_tokens, s0.reasoning_tokens) == (0, 0, 0, 0)

    # TokenUsage 全细项累加
    s1 = guard.record(
        TokenUsage(
            prompt_tokens=100,
            completion_tokens=40,
            total_tokens=140,
            cached_tokens=60,
            reasoning_tokens=25,
        )
    )
    assert s1.tokens_used == 140
    assert s1.prompt_tokens == 100
    assert s1.completion_tokens == 40
    assert s1.cached_tokens == 60
    assert s1.reasoning_tokens == 25

    # Mapping 细项累加（含缺省字段自动归零与 total_tokens 较大值语义保持）
    s2 = guard.record(
        {
            "prompt_tokens": 200,
            "completion_tokens": 50,
            "cached_tokens": 80,
            "reasoning_tokens": 30,
            "total_tokens": 260,
        }
    )
    assert s2.tokens_used == 400
    assert s2.prompt_tokens == 300
    assert s2.completion_tokens == 90
    assert s2.cached_tokens == 140
    assert s2.reasoning_tokens == 55

    s3 = guard.record({"prompt_tokens": 10, "completion_tokens": 5})
    assert s3.tokens_used == 415
    assert s3.prompt_tokens == 310
    assert s3.completion_tokens == 95
    assert s3.cached_tokens == 140
    assert s3.reasoning_tokens == 55

    # 裸 int 与 None 不改变四类细项
    s4 = guard.record(50)
    assert s4.tokens_used == 465
    assert (s4.prompt_tokens, s4.completion_tokens, s4.cached_tokens, s4.reasoning_tokens) == (310, 95, 140, 55)
    s5 = guard.record(None, calls=0)
    assert s5 == s4

    # 拒绝 bool / 负数 / None 细项（Mapping 与 TokenUsage 两条分支均严格校验）
    bad_mappings: list[dict[str, Any]] = [
        {"cached_tokens": -1},
        {"cached_tokens": True},
        {"cached_tokens": False},
        {"cached_tokens": None},
        {"reasoning_tokens": -5},
        {"reasoning_tokens": True},
        {"reasoning_tokens": False},
        {"reasoning_tokens": None},
        {"prompt_tokens": True},
        {"completion_tokens": -1},
    ]
    for bad_map in bad_mappings:
        with pytest.raises(ValueError):
            guard.record(bad_map)
    assert guard.snapshot() == s4

    with pytest.raises(ValueError):
        guard.record(TokenUsage(cached_tokens=-1))
    with pytest.raises(ValueError):
        guard.record(TokenUsage(reasoning_tokens=True))
    with pytest.raises(ValueError):
        guard.record(TokenUsage(cached_tokens=False))
    with pytest.raises(ValueError):
        guard.record(TokenUsage(reasoning_tokens=-2))
    assert guard.snapshot() == s4


def test_budget_guard_assert_within_budget_readonly_and_exact_limit() -> None:
    """验证 assert_within_budget() 只读不递增计数、不锁存熔断，达上限 == 与 max=0 均即拦。"""
    # max_tokens=0 / max_usd=0.0 / max_calls=0 预检立即拦截，但快照仍未锁存熔断
    z_tok = EvolveBudgetGuard(max_tokens=0)
    with pytest.raises(BudgetExceededError) as exc_tok:
        z_tok.assert_within_budget()
    assert exc_tok.value.snapshot.exceeded_dimension == "tokens"
    assert exc_tok.value.snapshot.is_exceeded is True
    assert exc_tok.value.retryable is False
    assert z_tok.snapshot().exceeded_dimension is None
    assert z_tok.snapshot().calls_used == 0

    z_usd = EvolveBudgetGuard(max_usd=0.0)
    with pytest.raises(BudgetExceededError) as exc_usd:
        z_usd.assert_within_budget()
    assert exc_usd.value.snapshot.exceeded_dimension == "usd"
    assert z_usd.snapshot().is_exceeded is False

    z_calls = EvolveBudgetGuard(max_calls=0)
    with pytest.raises(BudgetExceededError) as exc_calls:
        z_calls.assert_within_budget()
    assert exc_calls.value.snapshot.exceeded_dimension == "calls"
    assert z_calls.snapshot().is_exceeded is False

    # 正常余量下预检放行且不修改任何计数
    guard = EvolveBudgetGuard(max_tokens=100, max_usd=1.0, max_calls=2)
    pre = guard.assert_within_budget()
    assert pre.calls_used == 0 and pre.tokens_used == 0 and pre.cost_usd == 0.0 and not pre.is_exceeded

    guard.record(TokenUsage(prompt_tokens=60, completion_tokens=40, cached_tokens=10, reasoning_tokens=5), cost_usd=0.5)
    # tokens 恰好 == max_tokens：预检拦截，但快照计数不变且未锁存熔断
    with pytest.raises(BudgetExceededError) as eq_exc:
        guard.assert_within_budget()
    assert eq_exc.value.snapshot.exceeded_dimension == "tokens"
    assert eq_exc.value.snapshot.tokens_used == 100
    assert eq_exc.value.snapshot.calls_used == 1
    assert eq_exc.value.snapshot.prompt_tokens == 60
    assert eq_exc.value.snapshot.completion_tokens == 40
    assert eq_exc.value.snapshot.cached_tokens == 10
    assert eq_exc.value.snapshot.reasoning_tokens == 5
    after_pre = guard.snapshot()
    assert after_pre.is_exceeded is False
    assert after_pre.calls_used == 1
    assert after_pre.tokens_used == 100

    # 因为未锁存熔断，0 增量的记账仍可通过
    assert guard.record(0, cost_usd=0.0, calls=0).is_exceeded is False

    # 若真实熔断先锁存了 usd（即使 tokens 也 == max_tokens），预检必须返回已锁存的 usd 维度
    with pytest.raises(BudgetExceededError) as latch_exc:
        guard.record(0, cost_usd=0.6, calls=0)
    assert latch_exc.value.snapshot.exceeded_dimension == "usd"
    with pytest.raises(BudgetExceededError) as pre_latched:
        guard.assert_within_budget()
    assert pre_latched.value.snapshot.exceeded_dimension == "usd"
    assert pre_latched.value.snapshot.cost_usd == pytest.approx(1.1)

    # 全 None 上限始终放行
    assert EvolveBudgetGuard().assert_within_budget().is_exceeded is False


def test_budget_guard_charge_id_idempotent_and_concurrent() -> None:
    """验证 charge_id 幂等防双计（含首尾空白规范化、熔断态重放与多线程并发去重）。"""
    guard = EvolveBudgetGuard(max_tokens=150, max_calls=3)
    usage = TokenUsage(prompt_tokens=60, completion_tokens=40, cached_tokens=20, reasoning_tokens=10)

    s1 = guard.record(usage, cost_usd=0.2, charge_id="req-1")
    s1_dup = guard.record(usage, cost_usd=0.2, charge_id="  req-1  ")
    assert s1_dup == s1
    assert s1_dup.tokens_used == 100
    assert s1_dup.prompt_tokens == 60
    assert s1_dup.completion_tokens == 40
    assert s1_dup.cached_tokens == 20
    assert s1_dup.reasoning_tokens == 10
    assert s1_dup.cost_usd == pytest.approx(0.2)
    assert s1_dup.calls_used == 1

    # 空串 / 纯空白 charge_id 不参与去重（与未传一致）
    s2 = guard.record(10, cost_usd=0.05, charge_id="   ")
    assert s2.tokens_used == 110 and s2.calls_used == 2
    s3 = guard.record(10, cost_usd=0.05, charge_id="")
    assert s3.tokens_used == 120 and s3.calls_used == 3

    # 非 str / None 的 charge_id 显式报错且不污染计数
    with pytest.raises(TypeError):
        guard.record(10, charge_id=123)  # type: ignore[arg-type]
    assert guard.snapshot() == s3

    # 首次记账触发熔断后，重放同一 charge_id 仍抛 BudgetExceededError 且绝不二次累加
    with pytest.raises(BudgetExceededError) as first_trip:
        guard.record(50, cost_usd=0.1, calls=1, charge_id="req-trip")
    assert first_trip.value.snapshot.tokens_used == 170
    assert first_trip.value.snapshot.calls_used == 4
    assert first_trip.value.snapshot.exceeded_dimension == "tokens"

    with pytest.raises(BudgetExceededError) as replay_trip:
        guard.record(50, cost_usd=0.1, calls=1, charge_id="req-trip")
    assert replay_trip.value.snapshot == first_trip.value.snapshot

    # 此前已成功的 req-1 在熔断态重放：不累加但仍抛 BudgetExceededError
    with pytest.raises(BudgetExceededError) as replay_old:
        guard.record(usage, cost_usd=0.2, charge_id="req-1")
    assert replay_old.value.snapshot == first_trip.value.snapshot

    # 多线程并发同一批 charge_id：每个 unique charge_id 只精确计费一次
    workers = 16
    conc_guard = EvolveBudgetGuard(max_tokens=10_000, max_calls=100)
    barrier = threading.Barrier(workers)

    def _submit_same(idx: int) -> BudgetSnapshot:
        barrier.wait()
        cid = f"shared-{idx % 2}"
        return conc_guard.record(
            TokenUsage(prompt_tokens=30, completion_tokens=20, cached_tokens=5, reasoning_tokens=7),
            cost_usd=0.25,
            calls=1,
            charge_id=cid,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_submit_same, range(workers)))
    assert len(results) == workers
    final_snap = conc_guard.snapshot()
    assert final_snap.tokens_used == 100
    assert final_snap.prompt_tokens == 60
    assert final_snap.completion_tokens == 40
    assert final_snap.cached_tokens == 10
    assert final_snap.reasoning_tokens == 14
    assert final_snap.cost_usd == pytest.approx(0.5)
    assert final_snap.calls_used == 2


def test_budget_guard_multithreaded_and_async_concurrency() -> None:
    """验证多线程与协程并发累加严格原子且超限必熔断。"""
    workers = 16
    per_thread = 10
    total_expected = workers * per_thread
    # 上限设为总量的一半，并发结束后必须精准累计且触发熔断次数精确等于超限调用数
    guard = EvolveBudgetGuard(max_tokens=total_expected * 5, max_calls=total_expected // 2)
    barrier = threading.Barrier(workers)
    exceeded_count = 0
    ok_count = 0
    counter_lock = threading.Lock()

    def _run_worker() -> None:
        nonlocal exceeded_count, ok_count
        local_ok = 0
        local_err = 0
        barrier.wait()
        for _ in range(per_thread):
            try:
                guard.record(TokenUsage(total_tokens=10), cost_usd=0.01, calls=1)
                local_ok += 1
            except BudgetExceededError:
                local_err += 1
        with counter_lock:
            ok_count += local_ok
            exceeded_count += local_err

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_worker) for _ in range(workers)]
        for fut in futures:
            fut.result()

    snap = guard.snapshot()
    assert snap.tokens_used == total_expected * 10
    assert snap.calls_used == total_expected
    assert snap.cost_usd == pytest.approx(total_expected * 0.01)
    assert ok_count == total_expected // 2
    assert exceeded_count == total_expected - ok_count
    assert snap.is_exceeded is True

    # 协程并发校验
    async def _async_check() -> None:
        a_guard = EvolveBudgetGuard(max_calls=5)

        async def _task() -> bool:
            try:
                a_guard.record(5)
                return True
            except BudgetExceededError:
                return False

        results = await asyncio.gather(*(_task() for _ in range(12)))
        assert sum(results) == 5
        assert a_guard.snapshot().calls_used == 12
        assert a_guard.snapshot().exceeded_dimension == "calls"

    asyncio.run(_async_check())


def test_deterministic_shuffle_candidates_boundaries() -> None:
    """验证空集合、超过 26 候选（AA/AB/AZ/BA）、顺序无关性与重复标签报错。"""
    assert deterministic_shuffle_candidates([], seed_key="s1") == {}

    single = deterministic_shuffle_candidates(["only"], seed_key="s1")
    assert single == {"A": "only"}

    labels_53 = [f"cand_{i}" for i in range(53)]
    mapping = deterministic_shuffle_candidates(labels_53, seed_key="task-42|k=3|finals")
    keys = list(mapping.keys())
    assert len(keys) == 53
    assert keys[:3] == ["A", "B", "C"]
    assert keys[25] == "Z"
    assert keys[26] == "AA"
    assert keys[27] == "AB"
    assert keys[51] == "AZ"
    assert keys[52] == "BA"
    # 与原标签逆序输入应得到完全相同映射
    mapping_rev = deterministic_shuffle_candidates(list(reversed(labels_53)), seed_key="task-42|k=3|finals")
    assert mapping_rev == mapping

    # 重复标签破坏双射性，必须报错
    with pytest.raises(ValueError, match="重复"):
        deterministic_shuffle_candidates(["a", "b", "a"], seed_key="dup")


@pytest.mark.asyncio
async def test_build_blind_judgment_spec_and_run() -> None:
    """验证盲选 JudgmentSpec 辅助构造严守显式 failure_policy/max_tokens 红线并可完成自愈重试。"""
    with pytest.raises(ValueError):
        build_blind_judgment_spec(
            candidate_ids=["A", "B"],
            failure_policy="fail_closed",
            max_tokens=128,
            fallback=lambda: {"winner": "A"},
        )
    with pytest.raises(ValueError):
        build_blind_judgment_spec(candidate_ids=["A", ""], failure_policy="fail_closed", max_tokens=128)
    with pytest.raises(ValueError):
        build_blind_judgment_spec(candidate_ids=["A", "A"], failure_policy="fail_closed", max_tokens=128)
    with pytest.raises(ValueError):
        build_blind_judgment_spec(tool_name="   ", failure_policy="fail_closed", max_tokens=128)

    spec = build_blind_judgment_spec(
        name="pairwise_blind",
        candidate_ids=["A", "B"],
        failure_policy="fail_closed",
        max_tokens=200,
        max_attempts=2,
    )

    calls = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        # 第 1 次返回越界候选 Z，第 2 次纠正为合法匿名 ID B
        args = json.dumps({"winner": "Z" if calls == 1 else "B", "reason": "更准确"}, ensure_ascii=False)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"tc_{calls}",
                                    "type": "function",
                                    "function": {"name": "submit_blind_choice", "arguments": args},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    router = LlmRouter.from_dict(
        _router_cfg(),
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler))),
    )
    try:
        res = await run_judgment(
            spec,
            lambda _att, rej: JudgmentInput("请盲选更优候选", [("A", "foo"), ("B", "bar")], f"反馈:{rej or ''}"),
            router=router,
        )
        assert res.outcome == "ok"
        assert res.attempts == 2
        assert res.value == {"winner": "B", "reason": "更准确"}
    finally:
        await router.aclose()


@settings(max_examples=80, deadline=None)
@given(
    events=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=500),
            st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
            st.integers(min_value=0, max_value=3),
        ),
        max_size=30,
    ),
    max_tokens=st.one_of(st.none(), st.integers(min_value=0, max_value=2000)),
    max_usd=st.one_of(st.none(), st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False)),
    max_calls=st.one_of(st.none(), st.integers(min_value=0, max_value=20)),
)
def test_property_budget_guard_monotonic_and_hard_trip(
    events: list[tuple[int, float, int]],
    max_tokens: int | None,
    max_usd: float | None,
    max_calls: int | None,
) -> None:
    """属性测试：任意合法增量序列下，各维度累计严格单调不减，且一旦超限后续必保持熔断。"""
    guard = EvolveBudgetGuard(max_tokens=max_tokens, max_usd=max_usd, max_calls=max_calls)
    prev = guard.snapshot()
    tripped = False

    for tokens, usd, calls in events:
        try:
            curr = guard.record(tokens, cost_usd=usd, calls=calls)
            assert not tripped, "已触发熔断后不应再次放行"
            if max_tokens is not None:
                assert curr.tokens_used <= max_tokens
            if max_usd is not None:
                assert curr.cost_usd <= max_usd
            if max_calls is not None:
                assert curr.calls_used <= max_calls
        except BudgetExceededError as exc:
            tripped = True
            curr = exc.snapshot
            assert curr.is_exceeded is True

        assert curr.tokens_used >= prev.tokens_used
        assert curr.cost_usd >= prev.cost_usd
        assert curr.calls_used >= prev.calls_used
        prev = curr


@settings(max_examples=80, deadline=None)
@given(
    labels=st.lists(st.text(min_size=1, max_size=20), max_size=60, unique=True),
    seed_key=st.text(max_size=30),
)
def test_property_shuffle_deterministic_and_bijective(labels: list[str], seed_key: str) -> None:
    """属性测试：洗牌输出跨调用稳定、与输入顺序无关，且严格为匿名 ID <-> 原标签双射。"""
    m1 = deterministic_shuffle_candidates(labels, seed_key=seed_key)
    m2 = deterministic_shuffle_candidates(list(reversed(labels)), seed_key=seed_key)
    assert m1 == m2
    assert len(m1) == len(labels)
    assert len(set(m1.keys())) == len(labels)
    assert set(m1.values()) == set(labels)
