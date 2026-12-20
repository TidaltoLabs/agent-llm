"""多租户/多配置键控路由器 LRU 连接池（租约保护，绝不撞断在途流）。"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.router import LlmRouter
from tidaltolabs.agent_llm.types import LlmKitConfig

logger = logging.getLogger(__name__)

RouterBuilder = Callable[[], LlmRouter | Awaitable[LlmRouter]]
SyncRouterBuilder = Callable[[], LlmRouter]


def _canonicalize(value: Any) -> Any:
    """将嵌套配置值规范化为确定性、可 JSON 序列化的基础结构。"""
    if isinstance(value, Mapping):
        return {str(k): _canonicalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(v) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize(v) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, ensure_ascii=False, sort_keys=True))
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def config_fingerprint(config: LlmKitConfig, *, options_key: str = "") -> str:
    """计算脱敏的 SHA-256 配置指纹，确保凭据变更可触发轮换且绝不泄露明文 `api_key`。"""
    providers_payload = {
        pid: {
            "id": p.id,
            "base_url": p.base_url,
            "auth": {
                "type": p.auth.type,
                "token": p.auth.token,
                "header_name": p.auth.header_name,
                "query_param": p.auth.query_param,
            },
            "timeout_ms": p.timeout_ms,
            "default_headers": _canonicalize(p.default_headers),
            "proxy_url": p.proxy_url,
            "preset": p.preset,
            "extra_options": _canonicalize(p.extra_options),
        }
        for pid, p in sorted(config.providers.items())
    }
    models_payload = {
        mid: {
            "id": m.id,
            "provider": m.provider,
            "model_name": m.model_name,
            "kind": m.kind,
            "api": m.api,
            "context_window": m.context_window,
            "max_output_tokens": m.max_output_tokens,
            "compat": _canonicalize(m.compat),
            "cost_per_million_input": m.cost_per_million_input,
            "cost_per_million_output": m.cost_per_million_output,
        }
        for mid, m in sorted(config.models.items())
    }
    slots_payload = {
        sname: {
            "slot": s.slot,
            "kind": s.kind,
            "primary": s.primary,
            "fallbacks": list(s.fallbacks),
            "fail_open": s.fail_open,
        }
        for sname, s in sorted(config.slots.items())
    }
    payload = {
        "providers": providers_payload,
        "models": models_payload,
        "slots": slots_payload,
        "options_key": options_key,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class _PoolEntry:
    """单个键控路由器槽位条目（按对象身份追踪退役与租约归还）。"""

    key: str
    router: LlmRouter
    last_used: float
    lease_count: int = 0
    evicted: bool = False
    closed: bool = False

    def __hash__(self) -> int:
        return object.__hash__(self)

    def __eq__(self, other: object) -> bool:
        return self is other


async def _safe_aclose_router(router: LlmRouter) -> None:
    """安全关闭路由器并记录非致命异常，避免影响租约归还或其他条目回收。"""
    try:
        await router.aclose()
    except Exception as exc:
        logger.warning("[agent-llm.keyed_pool] 关闭已淘汰路由器时发生异常: %s", exc)


class KeyedRouterPool:
    """线程安全的有界 LRU 键控路由器池，支持 TTL 回收与在途租约保护。"""

    def __init__(self, *, max_size: int = 64, idle_ttl_sec: float | None = None) -> None:
        """初始化键控路由器池。

        参数:
            max_size: 活跃条目容量上限，必须为 >= 1 的整数。
            idle_ttl_sec: 空闲条目最大存活秒数（`None` 表示不按 TTL 过期）。
        """
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1:
            raise ValueError(f"max_size 必须为 >= 1 的整数，实际：{max_size!r}")
        if idle_ttl_sec is not None:
            if isinstance(idle_ttl_sec, bool) or not isinstance(idle_ttl_sec, (int, float)):
                raise ValueError(f"idle_ttl_sec 必须为正数或 None，实际：{idle_ttl_sec!r}")
            ttl_val = float(idle_ttl_sec)
            if not math.isfinite(ttl_val) or ttl_val <= 0:
                raise ValueError(f"idle_ttl_sec 必须为有限正数或 None，实际：{idle_ttl_sec!r}")
            self._idle_ttl_sec: float | None = ttl_val
        else:
            self._idle_ttl_sec = None

        self._max_size = max_size
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _PoolEntry] = OrderedDict()
        self._retired: set[_PoolEntry] = set()
        self._pending_close: list[LlmRouter] = []
        self._bg_close_tasks: set[asyncio.Task[None]] = set()
        self._evicted_total: int = 0
        self._closed = False

    def __repr__(self) -> str:
        with self._lock:
            return (
                f"KeyedRouterPool(max_size={self._max_size}, idle_ttl_sec={self._idle_ttl_sec!r}, "
                f"active={len(self._entries)}, retired={len(self._retired)}, closed={self._closed})"
            )

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def max_size(self) -> int:
        """返回活跃池容量上限。"""
        return self._max_size

    @property
    def idle_ttl_sec(self) -> float | None:
        """返回空闲条目 TTL 秒数。"""
        return self._idle_ttl_sec

    @property
    def retired_count(self) -> int:
        """已移出活跃表、仍有在途租约等待安全关闭的退役条目数（在途租约全部退出后归 `0`）。"""
        with self._lock:
            return len(self._retired)

    @property
    def evicted_total(self) -> int:
        """返回因 TTL 过期或容量超限累计移出活跃表的条目数（绝不随 `aclose()` 归零）。"""
        with self._lock:
            return self._evicted_total

    def _collect_expired_locked(self, now: float) -> list[LlmRouter]:
        """在持锁状态下摘除已过期的空闲条目。"""
        if self._idle_ttl_sec is None:
            return []
        expired: list[LlmRouter] = []
        for k, entry in list(self._entries.items()):
            if entry.lease_count == 0 and (now - entry.last_used) >= self._idle_ttl_sec:
                self._entries.pop(k, None)
                self._evicted_total += 1
                entry.evicted = True
                entry.closed = True
                expired.append(entry.router)
        return expired

    def _evict_overflow_locked(self, protect_key: str) -> list[LlmRouter]:
        """在持锁状态下按 LRU 淘汰超出容量上限的条目（优先空闲，全在途时延迟至归还后关闭）。"""
        to_close: list[LlmRouter] = []
        if len(self._entries) <= self._max_size:
            return to_close

        # 第一轮：优先淘汰 lease_count == 0 的最老空闲条目
        for k, entry in list(self._entries.items()):
            if len(self._entries) <= self._max_size:
                break
            if k == protect_key or entry.lease_count > 0:
                continue
            self._entries.pop(k, None)
            self._evicted_total += 1
            entry.evicted = True
            entry.closed = True
            to_close.append(entry.router)

        # 第二轮：若除当前键外全都在途，移出活跃表并标记 evicted，由最后一个归还者安全 aclose()
        for k, entry in list(self._entries.items()):
            if len(self._entries) <= self._max_size:
                break
            if k == protect_key:
                continue
            self._entries.pop(k, None)
            self._evicted_total += 1
            entry.evicted = True
            self._retired.add(entry)
        return to_close

    def _track_bg_task_locked(self, task: asyncio.Task[None]) -> None:
        """在已持有 `_lock` 时登记后台关闭任务，完成后自动移除。"""
        self._bg_close_tasks.add(task)

        def _on_done(done_task: asyncio.Task[None]) -> None:
            with self._lock:
                self._bg_close_tasks.discard(done_task)

        task.add_done_callback(_on_done)

    def _schedule_or_defer_close_locked(self, routers: list[LlmRouter]) -> None:
        """持锁处理关池竞态下遗留的路由器：优先在当前运行事件循环异步关闭，否则告警暂存待显式回收。"""
        if not routers:
            return
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is not None:
            try:
                close_task = running_loop.create_task(self._close_routers(routers))
            except RuntimeError:
                pass
            else:
                self._track_bg_task_locked(close_task)
                return
        self._pending_close.extend(routers)
        logger.warning(
            "[agent-llm.keyed_pool] 池已关闭且当前无运行事件循环，"
            "%d 个竞态构建/淘汰路由器已暂存，请调用 aclose()/aclose_current_loop() 完成回收",
            len(routers),
        )

    def _drain_pending_locked(self) -> list[LlmRouter]:
        if not self._pending_close:
            return []
        routers = list(self._pending_close)
        self._pending_close.clear()
        return routers

    async def _close_routers(self, routers: list[LlmRouter]) -> None:
        for idx, router in enumerate(routers):
            try:
                await _safe_aclose_router(router)
            except BaseException:
                # 取消或异常中断时把未完成关闭的路由器退回 _pending_close，严禁永久泄漏
                with self._lock:
                    self._pending_close.extend(routers[idx:])
                raise

    @contextlib.asynccontextmanager
    async def acquire(self, key: str, builder: RouterBuilder) -> AsyncIterator[LlmRouter]:
        """按租约借用指定 `key` 对应的路由器，保证并发 LRU 淘汰绝不撞断在途流或多步 ReAct。"""
        now = time.monotonic()
        entry: _PoolEntry | None = None
        to_close: list[LlmRouter] = []

        with self._lock:
            if self._closed:
                raise LlmError("ROUTER_CLOSED", "KeyedRouterPool 已关闭，禁止继续借用路由器", status_code=503)
            to_close.extend(self._collect_expired_locked(now))
            to_close.extend(self._drain_pending_locked())
            existing = self._entries.get(key)
            if existing is not None:
                existing.lease_count += 1
                existing.last_used = now
                self._entries.move_to_end(key)
                entry = existing

        if entry is None:
            try:
                produced = builder()
                built_router = await produced if inspect.isawaitable(produced) else produced
            except BaseException:
                # builder 失败或取消时归还已弹出的过期/待关闭条目；若期间已关池则尽力异步回收
                if to_close:
                    with self._lock:
                        if self._closed:
                            self._schedule_or_defer_close_locked(to_close)
                        else:
                            self._pending_close.extend(to_close)
                raise
            now_after = time.monotonic()
            discard_router: LlmRouter | None = None
            closed_during_build = False
            with self._lock:
                if self._closed:
                    closed_during_build = True
                else:
                    existing = self._entries.get(key)
                    if existing is not None:
                        # 并发构建同一 key 时复用先入表实例，多余实例在锁外安全关闭
                        existing.lease_count += 1
                        existing.last_used = now_after
                        self._entries.move_to_end(key)
                        entry = existing
                        discard_router = built_router
                    else:
                        entry = _PoolEntry(key=key, router=built_router, last_used=now_after, lease_count=1)
                        self._entries[key] = entry
                        self._entries.move_to_end(key)
                        to_close.extend(self._evict_overflow_locked(key))
            if closed_during_build:
                to_close.append(built_router)
                await self._close_routers(to_close)
                raise LlmError("ROUTER_CLOSED", "KeyedRouterPool 已在构建路由器期间关闭", status_code=503)
            if discard_router is not None:
                to_close.append(discard_router)

        assert entry is not None
        try:
            if to_close:
                await self._close_routers(to_close)
            yield entry.router
        finally:
            close_task: asyncio.Task[None] | None = None
            close_inline = False
            with self._lock:
                entry.lease_count -= 1
                entry.last_used = time.monotonic()
                if entry.evicted and entry.lease_count <= 0 and not entry.closed:
                    entry.closed = True
                    # 在同一锁临界区内创建并登记 close_task（或保留 _retired 至关闭完毕），
                    # 消除释放锁后 pool.aclose() 提前返回的微竞态窗口
                    try:
                        running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
                    except RuntimeError:
                        running_loop = None
                    if running_loop is not None:
                        try:
                            close_task = running_loop.create_task(_safe_aclose_router(entry.router))
                        except RuntimeError:
                            close_inline = True
                        else:
                            self._track_bg_task_locked(close_task)
                            self._retired.discard(entry)
                    else:
                        close_inline = True
            if close_task is not None:
                try:
                    await asyncio.shield(close_task)
                except asyncio.CancelledError:
                    # 不吞取消异常；后台 close_task 已保活并登记到 _bg_close_tasks，确保最终回收
                    raise
            elif close_inline:
                try:
                    await _safe_aclose_router(entry.router)
                finally:
                    with self._lock:
                        self._retired.discard(entry)

    def get_or_create(self, key: str, builder: SyncRouterBuilder) -> LlmRouter:
        """同步便捷获取或创建路由器（不持有租约；淘汰的空闲实例将延迟至后续异步关闭）。"""
        now = time.monotonic()
        evicted_routers: list[LlmRouter] = []
        result_router: LlmRouter | None = None

        with self._lock:
            if self._closed:
                raise LlmError("ROUTER_CLOSED", "KeyedRouterPool 已关闭，禁止继续获取路由器", status_code=503)
            evicted_routers.extend(self._collect_expired_locked(now))
            existing = self._entries.get(key)
            if existing is not None:
                existing.last_used = now
                self._entries.move_to_end(key)
                result_router = existing.router
                if evicted_routers:
                    # 命中活跃键不会进入新建分支，须立即将已摘除的过期条目登记至待关闭队列
                    self._pending_close.extend(evicted_routers)

        if result_router is None:
            try:
                built_router = builder()
            except BaseException:
                # builder 失败或取消时将已弹出的过期条目退回回收队列；若期间已关池则尽力异步回收
                if evicted_routers:
                    with self._lock:
                        if self._closed:
                            self._schedule_or_defer_close_locked(evicted_routers)
                        else:
                            self._pending_close.extend(evicted_routers)
                raise
            now_after = time.monotonic()
            with self._lock:
                if self._closed:
                    self._schedule_or_defer_close_locked([*evicted_routers, built_router])
                    raise LlmError("ROUTER_CLOSED", "KeyedRouterPool 已在构建路由器期间关闭", status_code=503)
                existing = self._entries.get(key)
                if existing is not None:
                    existing.last_used = now_after
                    self._entries.move_to_end(key)
                    result_router = existing.router
                    evicted_routers.append(built_router)
                else:
                    entry = _PoolEntry(key=key, router=built_router, last_used=now_after, lease_count=0)
                    self._entries[key] = entry
                    self._entries.move_to_end(key)
                    result_router = built_router
                    evicted_routers.extend(self._evict_overflow_locked(key))
                if evicted_routers:
                    self._pending_close.extend(evicted_routers)
        return result_router

    async def aclose_current_loop(self) -> int:
        """在当前运行事件循环内释放所有活跃路由器在本循环的隔离连接池，并回收待关闭条目。"""
        with self._lock:
            routers = [entry.router for entry in self._entries.values()]
        closed_total = 0
        for router in routers:
            closed_total += await router.aclose_current_loop()
        # 遍历活跃路由器后再摘取 _pending_close，防止中途取消导致待关闭条目永久丢失
        with self._lock:
            pending = self._drain_pending_locked()
        if pending:
            await self._close_routers(pending)
            closed_total += len(pending)
        return closed_total

    async def aclose(self) -> None:
        """关闭连接池：立即回收所有空闲条目，在途租约条目延迟至归还时安全关闭。"""
        to_close: list[LlmRouter] = []
        with self._lock:
            self._closed = True
            for entry in list(self._entries.values()):
                entry.evicted = True
                if entry.lease_count <= 0:
                    if not entry.closed:
                        entry.closed = True
                        to_close.append(entry.router)
                else:
                    self._retired.add(entry)
            self._entries.clear()
            to_close.extend(self._drain_pending_locked())

        await self._close_routers(to_close)

        # 在完成同步关闭队列后再快照后台关闭任务，覆盖关闭期间并发登记的任务
        with self._lock:
            pending_tasks = [t for t in self._bg_close_tasks if not t.done()]

        if pending_tasks:
            try:
                running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            cur_tasks = (
                [t for t in pending_tasks if t.get_loop() is running_loop] if running_loop is not None else []
            )
            if cur_tasks:
                try:
                    await asyncio.wait_for(asyncio.gather(*cur_tasks, return_exceptions=True), timeout=2.0)
                except (asyncio.TimeoutError, Exception) as exc:
                    logger.warning("[agent-llm.keyed_pool] 等待后台关闭任务超时或异常: %s", exc)

    async def __aenter__(self) -> KeyedRouterPool:
        """支持 `async with KeyedRouterPool(...) as pool:` 自动回收资源。"""
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()


__all__ = [
    "KeyedRouterPool",
    "RouterBuilder",
    "SyncRouterBuilder",
    "config_fingerprint",
]
