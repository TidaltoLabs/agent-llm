"""KeyedRouterPool 与 config_fingerprint 并发 LRU 淘汰与租约安全单元测试。"""

from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from tidaltolabs.agent_llm import (
    AuthConfig,
    KeyedRouterPool,
    LlmError,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
    config_fingerprint,
)


def _cfg(token: str, base_url: str = "http://tenant.local/v1") -> LlmKitConfig:
    return LlmKitConfig(
        providers={
            "p": ProviderConfig(
                id="p",
                base_url=base_url,
                auth=AuthConfig(type="bearer", token=token),
            )
        },
        models={
            "p/m": ModelSpec(
                id="p/m", provider="p", model_name="qwen", kind="chat", api="openai-completions"
            )
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
    )


def test_config_fingerprint_masks_secret_and_detects_changes() -> None:
    """验证指纹为脱敏 SHA-256，不泄露明文 api_key，且对凭据/选项变更敏感。"""
    secret = "sk-super-secret-value-12345"
    fp1 = config_fingerprint(_cfg(secret))
    fp2 = config_fingerprint(_cfg(secret))
    fp_other_key = config_fingerprint(_cfg("sk-another-secret"))
    fp_other_opt = config_fingerprint(_cfg(secret), options_key="zh")

    assert len(fp1) == 64
    assert secret not in fp1
    assert fp1 == fp2
    assert fp1 != fp_other_key
    assert fp1 != fp_other_opt


def test_keyed_pool_param_validation() -> None:
    """验证 max_size 与 idle_ttl_sec 参数校验。"""
    with pytest.raises(ValueError, match="max_size"):
        KeyedRouterPool(max_size=0)
    with pytest.raises(ValueError, match="max_size"):
        KeyedRouterPool(max_size=True)
    with pytest.raises(ValueError, match="idle_ttl_sec"):
        KeyedRouterPool(idle_ttl_sec=-1.0)
    with pytest.raises(ValueError, match="idle_ttl_sec"):
        KeyedRouterPool(idle_ttl_sec=float("nan"))


async def test_keyed_pool_lru_prefers_idle_and_protects_inflight_leases() -> None:
    """验证 LRU 淘汰优先选择 lease_count==0 条目，全在途时延迟至最后一个归还者安全 aclose。"""
    closed_ids: list[str] = []

    class _TrackedRouter(LlmRouter):
        def __init__(self, tag: str) -> None:
            super().__init__(_cfg(f"tok-{tag}"))
            self.tag = tag
            self.is_closed = False

        async def aclose(self) -> None:
            self.is_closed = True
            closed_ids.append(self.tag)
            await super().aclose()

    async with KeyedRouterPool(max_size=2) as pool:
        assert pool.evicted_total == 0
        assert pool.retired_count == 0
        async with pool.acquire("a", lambda: _TrackedRouter("a")) as ra:
            # 1. b 空闲，c 入池应优先淘汰空闲 b 而保留在途 a
            async with pool.acquire("b", lambda: _TrackedRouter("b")) as rb:
                assert isinstance(rb, _TrackedRouter)
            assert len(pool) == 2

            async with pool.acquire("c", lambda: _TrackedRouter("c")) as rc:
                assert isinstance(rc, _TrackedRouter)
                assert closed_ids == ["b"]
                assert pool.evicted_total == 1
                assert pool.retired_count == 0
                assert isinstance(ra, _TrackedRouter) and not ra.is_closed

                # 2. 此时 a 与 c 均在途（lease_count==1），d 入池触发全在途淘汰：a 被移出活跃表但不被撞断！
                async with pool.acquire("d", lambda: _TrackedRouter("d")) as rd:
                    assert isinstance(rd, _TrackedRouter)
                    assert len(pool) == 2
                    assert pool.retired_count == 1
                    assert pool.evicted_total == 2
                    assert not ra.is_closed
                    assert "a" not in closed_ids
                    # 3. 归还 c 与 d 后 a 仍未关闭
                assert not ra.is_closed
            assert not ra.is_closed
        # 4. 最后一个持有 a 的租约归还后，a 被确定性安全关闭
        assert ra.is_closed
        assert "a" in closed_ids
        assert pool.retired_count == 0
        assert pool.evicted_total == 2
    # 5. aclose() 完成后 retired_count 归 0，而 evicted_total 保留累计值不归零
    assert pool.retired_count == 0
    assert pool.evicted_total == 2


async def test_keyed_pool_inflight_stream_survives_eviction() -> None:
    """验证并发 LRU 淘汰不会撞断正在进行的 SSE 流式响应。"""
    gate = asyncio.Event()

    async def slow_stream(_req: httpx.Request) -> httpx.Response:
        sse = (
            'data: {"model":"qwen","choices":[{"delta":{"content":"part1"}}]}\n\n'
            'data: {"model":"qwen","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        )
        await gate.wait()
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    def _build(tok: str) -> LlmRouter:
        cli = httpx.AsyncClient(transport=httpx.MockTransport(slow_stream))
        return LlmRouter(_cfg(tok), options=RouterOptions(http_client=cli))

    async with KeyedRouterPool(max_size=1) as pool:
        async def _stream_tenant1() -> str:
            async with pool.acquire("t1", lambda: _build("tok-1")) as r1:
                parts = [c.delta async for c in r1.chat("chat.main").stream([LlmMessage.text("user", "hi")])]
                return "".join(parts)

        t1 = asyncio.create_task(_stream_tenant1())
        await asyncio.sleep(0.02)
        # 在 t1 仍在等待流期间，t2 抢占容量 1 的池位并触发 t1 淘汰
        async with pool.acquire("t2", lambda: _build("tok-2")) as r2:
            assert r2.config.providers["p"].auth.token == "tok-2"
            assert pool.retired_count == 1
        gate.set()
        assert await t1 == "part1"
        assert pool.retired_count == 0


async def test_keyed_pool_ttl_get_or_create_and_aclose() -> None:
    """验证 idle_ttl_sec 过期清理、get_or_create 同步便捷接口、aclose_current_loop 与关闭后拒接。"""
    created: list[str] = []

    def _make(tag: str) -> LlmRouter:
        created.append(tag)
        return LlmRouter(_cfg(f"tok-{tag}"), options=RouterOptions(loop_isolated_clients=True))

    pool = KeyedRouterPool(max_size=2, idle_ttl_sec=0.05)
    r1 = pool.get_or_create("k1", lambda: _make("1"))
    r1_same = pool.get_or_create("k1", lambda: _make("1-dup"))
    assert r1 is r1_same
    assert created == ["1"]

    # 同步淘汰后由 aclose_current_loop 安全回收
    _ = pool.get_or_create("k2", lambda: _make("2"))
    _ = pool.get_or_create("k3", lambda: _make("3"))
    assert len(pool) == 2
    assert pool.evicted_total == 1
    closed_cnt = await pool.aclose_current_loop()
    assert closed_cnt >= 1

    # 等待 TTL 过期后重新 acquire 触发新构建
    await asyncio.sleep(0.08)
    assert time.monotonic() > 0
    async with pool.acquire("k2", lambda: _make("2-new")) as r2_new:
        assert r2_new.config.providers["p"].auth.token == "tok-2-new"
    assert pool.evicted_total == 3

    await pool.aclose()
    assert pool.retired_count == 0
    assert pool.evicted_total == 3
    with pytest.raises(LlmError) as exc_info:
        async with pool.acquire("k4", lambda: _make("4")):
            pass
    assert exc_info.value.error_code == "ROUTER_CLOSED"
    with pytest.raises(LlmError) as exc_info2:
        pool.get_or_create("k5", lambda: _make("5"))
    assert exc_info2.value.error_code == "ROUTER_CLOSED"


async def test_keyed_pool_builder_error_and_close_cancel_never_leak_evicted() -> None:
    """验证 acquire/get_or_create 中 builder 抛错或 _close_routers 中途被取消时过期路由器均不泄漏。"""
    closed_tags: list[str] = []

    class _Tracked(LlmRouter):
        def __init__(self, tag: str, *, gate: asyncio.Event | None = None) -> None:
            super().__init__(_cfg(f"tok-{tag}"))
            self.tag = tag
            self.gate = gate

        async def aclose(self) -> None:
            if self.gate is not None:
                await self.gate.wait()
            closed_tags.append(self.tag)
            await super().aclose()

    # 1. acquire()：过期条目弹出后 builder() 抛错，后续 pool.aclose() 必须回收它
    pool = KeyedRouterPool(max_size=2, idle_ttl_sec=0.03)
    async with pool.acquire("exp1", lambda: _Tracked("exp1")):
        pass
    await asyncio.sleep(0.05)

    def _boom_builder() -> LlmRouter:
        raise RuntimeError("builder failed")

    with pytest.raises(RuntimeError, match="builder failed"):
        async with pool.acquire("new1", _boom_builder):
            pass
    assert "exp1" not in closed_tags
    await pool.aclose()
    assert closed_tags == ["exp1"]

    # 2. get_or_create()：过期条目弹出后 builder() 抛错，后续 pool.aclose() 必须回收它
    closed_tags.clear()
    pool2 = KeyedRouterPool(max_size=2, idle_ttl_sec=0.03)
    _ = pool2.get_or_create("exp2", lambda: _Tracked("exp2"))
    await asyncio.sleep(0.05)
    with pytest.raises(RuntimeError, match="builder failed"):
        pool2.get_or_create("new2", _boom_builder)
    await pool2.aclose()
    assert closed_tags == ["exp2"]

    # 3. _close_routers 中途被 CancelledError 打断时剩余未关闭实例退回 _pending_close，aclose 补关
    closed_tags.clear()
    slow_gate = asyncio.Event()
    pool3 = KeyedRouterPool(max_size=4)
    r_slow = _Tracked("slow", gate=slow_gate)
    r_rest = _Tracked("rest")
    task = asyncio.create_task(pool3._close_routers([r_slow, r_rest]))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    slow_gate.set()
    await pool3.aclose()
    assert "slow" in closed_tags and "rest" in closed_tags


async def test_keyed_pool_aclose_waits_for_last_lease_bg_close_task() -> None:
    """验证最后租约归还者在锁内即登记关闭任务，pool.aclose() 不会提前返回。"""
    pool = KeyedRouterPool(max_size=1)
    entered_a = asyncio.Event()
    release_a = asyncio.Event()
    fin = asyncio.Event()
    allow_close = asyncio.Event()

    class _SlowCloseRouter(LlmRouter):
        def __init__(self, tag: str) -> None:
            super().__init__(_cfg(f"tok-{tag}"))
            self.tag = tag

        async def aclose(self) -> None:
            if self.tag == "a":
                await allow_close.wait()
                fin.set()
            await super().aclose()

    async def _hold_a() -> None:
        async with pool.acquire("a", lambda: _SlowCloseRouter("a")):
            entered_a.set()
            await release_a.wait()

    t_hold = asyncio.create_task(_hold_a())
    await entered_a.wait()
    async with pool.acquire("b", lambda: _SlowCloseRouter("b")):
        pass
    assert pool.retired_count == 1
    release_a.set()
    await asyncio.sleep(0.01)
    assert pool.retired_count == 0
    t_close = asyncio.create_task(pool.aclose())
    await asyncio.sleep(0.01)
    assert not t_close.done()
    allow_close.set()
    await t_close
    await t_hold
    assert fin.is_set()


async def test_get_or_create_close_race_auto_closes_in_running_loop_and_warns_without_loop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证 get_or_create 竞态关池时：有运行循环自动异步关闭，无运行循环告警并暂存待回收。"""
    import threading

    closed_tags: list[str] = []

    class _Tracked(LlmRouter):
        def __init__(self, tag: str) -> None:
            super().__init__(_cfg(f"tok-{tag}"))
            self.tag = tag

        async def aclose(self) -> None:
            closed_tags.append(self.tag)
            await super().aclose()

    # 1. 有运行事件循环：builder() 执行期间 pool 被并发关池，抛出 ROUTER_CLOSED 后自动异步关闭新建与过期实例
    pool = KeyedRouterPool(max_size=2, idle_ttl_sec=0.03)
    _ = pool.get_or_create("exp", lambda: _Tracked("exp"))
    await asyncio.sleep(0.05)

    def _race_builder() -> LlmRouter:
        with pool._lock:
            pool._closed = True
        return _Tracked("race-built")

    with pytest.raises(LlmError) as exc_info:
        pool.get_or_create("new", _race_builder)
    assert exc_info.value.error_code == "ROUTER_CLOSED"
    await asyncio.sleep(0.02)
    assert "exp" in closed_tags and "race-built" in closed_tags
    await pool.aclose()

    # 2. 无运行事件循环（独立线程）：记录 warning 并暂存，随后显式 aclose() 完成回收
    closed_tags.clear()
    pool_no_loop = KeyedRouterPool(max_size=2)
    captured_exc: list[BaseException] = []

    def _thread_worker() -> None:
        def _race_build_no_loop() -> LlmRouter:
            with pool_no_loop._lock:
                pool_no_loop._closed = True
            return _Tracked("no-loop-built")

        try:
            pool_no_loop.get_or_create("k", _race_build_no_loop)
        except BaseException as exc:
            captured_exc.append(exc)

    with caplog.at_level("WARNING"):
        th = threading.Thread(target=_thread_worker)
        th.start()
        th.join(timeout=2)
    assert len(captured_exc) == 1 and isinstance(captured_exc[0], LlmError)
    assert captured_exc[0].error_code == "ROUTER_CLOSED"
    assert any("暂存" in rec.message for rec in caplog.records)
    assert "no-loop-built" not in closed_tags
    await pool_no_loop.aclose()
    assert closed_tags == ["no-loop-built"]


async def test_get_or_create_active_hit_flushes_expired_routers() -> None:
    """v1.2.0-rc.3 P1：get_or_create 命中活跃键时，同轮摘除的过期路由器不得永久泄漏。"""
    closed_tags: list[str] = []

    class _Tracked(LlmRouter):
        def __init__(self, tag: str) -> None:
            super().__init__(_cfg(f"tok-{tag}"))
            self.tag = tag
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True
            closed_tags.append(self.tag)
            await super().aclose()

    pool = KeyedRouterPool(max_size=4, idle_ttl_sec=0.06)
    expired_router = _Tracked("expired")
    _ = pool.get_or_create("k_exp", lambda: expired_router)
    await asyncio.sleep(0.04)
    live_router = _Tracked("live")
    _ = pool.get_or_create("k_live", lambda: live_router)
    # 再等 0.04s：k_exp 空闲 0.08s 已过期，k_live 空闲 0.04s 仍活跃
    await asyncio.sleep(0.04)

    got = pool.get_or_create("k_live", lambda: _Tracked("should-not-build"))
    assert got is live_router
    assert pool.evicted_total == 1
    assert not expired_router.closed

    await pool.aclose()
    assert expired_router.closed is True
    assert live_router.closed is True
    assert "expired" in closed_tags and "live" in closed_tags


async def test_aclose_current_loop_cancel_preserves_pending_and_aclose_waits_bg_tasks() -> None:
    """v1.2.0-rc.3 P2：aclose_current_loop 取消不丢待关闭条目；aclose 会等待同步关闭期登记的后台任务。"""
    closed_tags: list[str] = []

    class _CancelLoopRouter(LlmRouter):
        def __init__(self, tag: str, *, cancel_loop: bool = False) -> None:
            super().__init__(_cfg(f"tok-{tag}"))
            self.tag = tag
            self.cancel_loop = cancel_loop
            self.closed = False

        async def aclose_current_loop(self) -> int:
            if self.cancel_loop:
                raise asyncio.CancelledError()
            return await super().aclose_current_loop()

        async def aclose(self) -> None:
            self.closed = True
            closed_tags.append(self.tag)
            await super().aclose()

    # 1. aclose_current_loop 遍历活跃路由器时被取消，pending 队列不得丢失
    pool = KeyedRouterPool(max_size=4)
    r_active = _CancelLoopRouter("active", cancel_loop=True)
    r_pending = _CancelLoopRouter("pending")
    _ = pool.get_or_create("a", lambda: r_active)
    with pool._lock:
        pool._pending_close.append(r_pending)

    with pytest.raises(asyncio.CancelledError):
        await pool.aclose_current_loop()
    assert r_pending.closed is False

    await pool.aclose()
    assert r_pending.closed is True
    assert r_active.closed is True

    # 2. aclose() 在 _close_routers(to_close) 期间并发登记的后台关闭任务也必须被等待完成
    bg_finished = asyncio.Event()
    bg_allow = asyncio.Event()
    pool2 = KeyedRouterPool(max_size=4)

    async def _late_bg_job() -> None:
        await bg_allow.wait()
        bg_finished.set()

    class _SpawnBgOnCloseRouter(LlmRouter):
        async def aclose(self) -> None:
            t = asyncio.create_task(_late_bg_job())
            with pool2._lock:
                pool2._track_bg_task_locked(t)
            await super().aclose()

    _ = pool2.get_or_create("spawner", lambda: _SpawnBgOnCloseRouter(_cfg("tok-spawner")))
    close_task = asyncio.create_task(pool2.aclose())
    await asyncio.sleep(0.02)
    assert not close_task.done()
    bg_allow.set()
    await close_task
    assert bg_finished.is_set()
    assert not hasattr(pool2, "_track_bg_task")
