"""HTTP 连接池与跨事件循环客户端生命周期管理（从 router.py 拆分）。"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import logging
import threading
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, Protocol, runtime_checkable

import httpx

from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.types import ProviderConfig

logger = logging.getLogger(__name__)


@runtime_checkable
class AsyncHttpClientLike(Protocol):
    """轻量异步 HTTP 客户端结构协议，兼容真实 `httpx.AsyncClient` 与自定义代理/测试桩。"""

    @property
    def is_closed(self) -> bool: ...

    async def aclose(self) -> None: ...


HttpClientFactory = Callable[
    [ProviderConfig],
    contextlib.AbstractAsyncContextManager[Any] | AsyncHttpClientLike,
]


def _router_closed_error(message: str) -> LlmError:
    return LlmError("ROUTER_CLOSED", message, status_code=503, retryable=False)


class HttpClientPool:
    """管理供应商连接池、在途引用计数、延迟退役与多事件循环隔离回收。"""

    def __init__(
        self,
        *,
        get_provider: Callable[[str], ProviderConfig | None],
        http_client: httpx.AsyncClient | None = None,
        http_client_factory: HttpClientFactory | None = None,
        loop_isolated_clients: bool = False,
    ) -> None:
        self._get_provider = get_provider
        self._external_http_client = http_client
        self._http_client_factory = http_client_factory
        self._loop_isolated_clients = bool(loop_isolated_clients and http_client is None)
        self._owned_clients: dict[str, httpx.AsyncClient] = {}
        self._loop_clients: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, dict[str, httpx.AsyncClient]
        ] = weakref.WeakKeyDictionary()
        self._client_exit_cbs: dict[int, Callable[[], Awaitable[None]]] = {}
        self._inflight_counts: dict[int, int] = {}
        self._retired_clients: dict[int, httpx.AsyncClient] = {}
        self._bg_close_tasks: set[asyncio.Task[None]] = set()
        self._bg_close_futures: set[concurrent.futures.Future[None]] = set()
        self._closed = False
        self._lock = threading.RLock()

    @property
    def lock(self) -> threading.RLock:
        """暴露内部池锁以支持配置快照更新与连接池状态原子切换。"""
        return self._lock

    @staticmethod
    def _build_default_client(provider: ProviderConfig) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {"timeout": provider.timeout_ms / 1000.0}
        if provider.proxy_url:
            kwargs["proxy"] = provider.proxy_url
        return httpx.AsyncClient(**kwargs)

    async def _create_provider_http_client(self, provider: ProviderConfig) -> httpx.AsyncClient:
        """创建托管 HTTP 客户端；若配置了 `http_client_factory`，兼容 ACM 与普通 AsyncClient。"""
        if self._http_client_factory is None:
            return self._build_default_client(provider)
        produced = self._http_client_factory(provider)
        if isinstance(produced, AsyncHttpClientLike):
            return produced  # type: ignore[return-value]
        client = await produced.__aenter__()

        async def _exit() -> None:
            await produced.__aexit__(None, None, None)

        with self._lock:
            self._client_exit_cbs[id(client)] = _exit
        return client

    async def safe_aclose_client(self, client: httpx.AsyncClient) -> None:
        """安全关闭单个客户端实例（优先执行 ACM 退栈回调），吞掉跨事件循环或底层传输关闭的非致命异常。"""
        cid = id(client)
        with self._lock:
            exit_cb = self._client_exit_cbs.pop(cid, None)
        if exit_cb is not None:
            try:
                await exit_cb()
            except Exception:
                pass
            if not client.is_closed:
                try:
                    await client.aclose()
                except Exception:
                    pass
            return
        if client.is_closed:
            return
        try:
            await client.aclose()
        except Exception:
            pass

    def _track_bg_task(self, task: asyncio.Task[None]) -> None:
        with self._lock:
            self._bg_close_tasks.add(task)

        def _on_done(done_task: asyncio.Task[None]) -> None:
            with self._lock:
                self._bg_close_tasks.discard(done_task)

        task.add_done_callback(_on_done)

    def _retire_or_collect_locked(
        self,
        client: httpx.AsyncClient,
        target_close_now: list[httpx.AsyncClient],
        *,
        skip_closed_without_exit: bool = True,
    ) -> None:
        """在持有 `_lock` 时统一判定客户端是延迟退役还是立即关闭。"""
        cid = id(client)
        if skip_closed_without_exit and client.is_closed and cid not in self._client_exit_cbs:
            return
        if self._inflight_counts.get(cid, 0) > 0:
            self._retired_clients[cid] = client
        else:
            target_close_now.append(client)

    def _collect_closed_loop_clients_locked(self) -> list[httpx.AsyncClient]:
        """在持有 `_lock` 时弹出所有已关闭事件循环的连接池，断开对已结束 loop 的引用链。"""
        stale: list[httpx.AsyncClient] = []
        for lp in [lp for lp in list(self._loop_clients.keys()) if lp.is_closed()]:
            pool = self._loop_clients.pop(lp, {})
            for client in pool.values():
                self._retire_or_collect_locked(client, stale)
        return stale

    def schedule_loop_close(self, lp: asyncio.AbstractEventLoop, client: httpx.AsyncClient) -> bool:
        """尝试将非当前活跃事件循环的客户端关闭操作投递回所属 loop 线程执行。"""
        if (client.is_closed and id(client) not in self._client_exit_cbs) or lp.is_closed():
            return False
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if lp is running_loop:
            coro = self.safe_aclose_client(client)
            try:
                task = lp.create_task(coro)
            except RuntimeError:
                coro.close()
                return False
            self._track_bg_task(task)
            return True

        if not lp.is_running():
            return False
        coro = self.safe_aclose_client(client)
        try:
            fut = asyncio.run_coroutine_threadsafe(coro, lp)
        except RuntimeError:
            coro.close()
            return False
        with self._lock:
            self._bg_close_futures.add(fut)

        def _on_fut_done(done_fut: concurrent.futures.Future[None]) -> None:
            with self._lock:
                self._bg_close_futures.discard(done_fut)

        fut.add_done_callback(_on_fut_done)
        return True

    def get_client(self, provider: ProviderConfig) -> httpx.AsyncClient:
        """同步获取或创建当前配置对应的托管 HTTP 客户端（仅供 `borrow()` 内部配合引用计数使用）。

        注意：若直接单独调用且传入过期配置，新建的临时客户端会被挂入 `_retired_clients`
        但不会递增 `_inflight_counts`，需由调用方确保后续回收。
        """
        if self._external_http_client is not None:
            return self._external_http_client
        with self._lock:
            current = self._get_provider(provider.id)
            pool: dict[str, httpx.AsyncClient] = (
                self._loop_clients.setdefault(asyncio.get_running_loop(), {})
                if self._loop_isolated_clients
                else self._owned_clients
            )
            if current == provider:
                existing = pool.get(provider.id)
                if existing is not None and not existing.is_closed:
                    return existing
                client = self._build_default_client(provider)
                pool[provider.id] = client
                return client
            # 热重载期间若持有的仍是旧 ProviderConfig：分配临时客户端并直接挂入退役池，退出借用即释放且不污染当前池
            temp_client = self._build_default_client(provider)
            self._retired_clients[id(temp_client)] = temp_client
            return temp_client

    @contextlib.asynccontextmanager
    async def borrow(self, provider: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
        """借用连接池并记录在途引用计数；支持 `http_client_factory` 与 `loop_isolated_clients=True` 协同池化。"""
        with self._lock:
            if self._closed:
                raise _router_closed_error("路由器已关闭，禁止继续借用或新建 HTTP 客户端")
        if self._http_client_factory is not None and not self._loop_isolated_clients:
            produced = self._http_client_factory(provider)
            if isinstance(produced, AsyncHttpClientLike):
                try:
                    yield produced  # type: ignore[misc]
                finally:
                    await self.safe_aclose_client(produced)  # type: ignore[arg-type]
            else:
                async with produced as custom_client:
                    yield custom_client
            return
        if self._external_http_client is not None:
            yield self._external_http_client
            return

        stale_closed: list[httpx.AsyncClient] = []
        if self._loop_isolated_clients:
            with self._lock:
                if self._loop_clients:
                    stale_closed = self._collect_closed_loop_clients_locked()
        for stale_client in stale_closed:
            await self.safe_aclose_client(stale_client)

        need_factory_create = False
        is_stale_provider = False
        client: httpx.AsyncClient | None = None
        discard_created: httpx.AsyncClient | None = None
        stale_replaced: httpx.AsyncClient | None = None
        cid = 0
        with self._lock:
            if self._closed:
                raise _router_closed_error("路由器已关闭，禁止继续借用或新建 HTTP 客户端")
            if self._http_client_factory is not None and self._loop_isolated_clients:
                current = self._get_provider(provider.id)
                loop = asyncio.get_running_loop()
                pool = self._loop_clients.setdefault(loop, {})
                if current == provider:
                    existing = pool.get(provider.id)
                    if existing is not None and not existing.is_closed:
                        client = existing
                        cid = id(client)
                        self._inflight_counts[cid] = self._inflight_counts.get(cid, 0) + 1
                    else:
                        need_factory_create = True
                else:
                    need_factory_create = True
                    is_stale_provider = True
            else:
                # 在同一临界区内选定/装入 client 并立即递增在途计数，消除 TOCTOU 锁空窗
                client = self.get_client(provider)
                cid = id(client)
                self._inflight_counts[cid] = self._inflight_counts.get(cid, 0) + 1

        if need_factory_create:
            created = await self._create_provider_http_client(provider)
            discard_created = None
            stale_replaced = None
            closed_during_create = False
            created_registered = False
            try:
                with self._lock:
                    if self._closed:
                        closed_during_create = True
                    elif is_stale_provider or self._get_provider(provider.id) != provider:
                        # 工厂异步创建期间可能发生 reload()，重获锁后必须二次校验当前配置未变更
                        client = created
                        self._retired_clients[id(created)] = created
                        created_registered = True
                    else:
                        loop = asyncio.get_running_loop()
                        pool = self._loop_clients.setdefault(loop, {})
                        existing = pool.get(provider.id)
                        if existing is not None and not existing.is_closed:
                            client = existing
                            discard_created = created
                        else:
                            if existing is not None and id(existing) in self._client_exit_cbs:
                                if self._inflight_counts.get(id(existing), 0) > 0:
                                    self._retired_clients[id(existing)] = existing
                                else:
                                    stale_replaced = existing
                            pool[provider.id] = created
                            client = created
                            created_registered = True
                    if not closed_during_create:
                        cid = id(client)
                        self._inflight_counts[cid] = self._inflight_counts.get(cid, 0) + 1
            except BaseException:
                if not created_registered:
                    await self.safe_aclose_client(created)
                raise
            if closed_during_create:
                await self.safe_aclose_client(created)
                raise _router_closed_error("路由器已在客户端创建期间关闭，已立即回收新建客户端")

        assert client is not None
        try:
            # 将丢弃/替换客户端的异步回收纳入 finally 保护，避免 CancelledError 泄漏 _inflight_counts
            if discard_created is not None:
                await self.safe_aclose_client(discard_created)
            if stale_replaced is not None:
                await self.safe_aclose_client(stale_replaced)
            yield client
        finally:
            retired: httpx.AsyncClient | None = None
            with self._lock:
                remaining = self._inflight_counts.get(cid, 0) - 1
                if remaining <= 0:
                    self._inflight_counts.pop(cid, None)
                    retired = self._retired_clients.pop(cid, None)
                else:
                    self._inflight_counts[cid] = remaining
            if retired is not None:
                close_task = asyncio.create_task(self.safe_aclose_client(retired))
                self._track_bg_task(close_task)
                try:
                    await asyncio.shield(close_task)
                except asyncio.CancelledError:
                    # 不吞取消异常；后台 close_task 已登记到 _bg_close_tasks，确保退役客户端最终回收
                    raise

    async def reload_providers(
        self,
        old_providers: Mapping[str, ProviderConfig],
        new_providers: Mapping[str, ProviderConfig],
        on_swap_locked: Callable[[], None],
    ) -> None:
        """在池锁保护下原子替换配置快照，并回收或延迟退役失效供应商客户端。"""
        to_close_now: list[httpx.AsyncClient] = []
        to_schedule: list[tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = []
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        with self._lock:
            on_swap_locked()
            stale_ids = [
                pid
                for pid, p in old_providers.items()
                if pid not in new_providers or new_providers[pid] != p
            ]
            for pid in stale_ids:
                client = self._owned_clients.pop(pid, None)
                if client is not None:
                    self._retire_or_collect_locked(client, to_close_now, skip_closed_without_exit=True)
            if self._loop_isolated_clients and self._loop_clients:
                to_close_now.extend(self._collect_closed_loop_clients_locked())
                for lp, pool in list(self._loop_clients.items()):
                    for pid in stale_ids:
                        client = pool.pop(pid, None)
                        if client is None or (client.is_closed and id(client) not in self._client_exit_cbs):
                            continue
                        if self._inflight_counts.get(id(client), 0) > 0:
                            self._retired_clients[id(client)] = client
                        elif lp is running_loop or lp.is_closed():
                            to_close_now.append(client)
                        else:
                            to_schedule.append((lp, client))

        await self._flush_close_lists(to_schedule, to_close_now)

    async def aclose_current_loop(self) -> int:
        """在当前运行中事件循环内关闭并移除本循环隔离连接池。"""
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            return 0
        to_close_now: list[httpx.AsyncClient] = []
        with self._lock:
            if self._loop_clients:
                cur_pool = self._loop_clients.pop(running_loop, {})
                for client in cur_pool.values():
                    self._retire_or_collect_locked(client, to_close_now)
                to_close_now.extend(self._collect_closed_loop_clients_locked())
        for client in to_close_now:
            await self.safe_aclose_client(client)
        return len(to_close_now)

    async def aclose(self) -> None:
        """标记连接池已关闭并安全回收所有内部托管客户端及后台关闭任务。"""
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        to_close_now: list[httpx.AsyncClient] = []
        to_schedule: list[tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = []
        with self._lock:
            self._closed = True
            for client in self._owned_clients.values():
                self._retire_or_collect_locked(client, to_close_now, skip_closed_without_exit=False)
            self._owned_clients.clear()
            if self._loop_clients:
                if running_loop is not None:
                    cur_pool = self._loop_clients.pop(running_loop, {})
                    for client in cur_pool.values():
                        self._retire_or_collect_locked(client, to_close_now, skip_closed_without_exit=False)
                to_close_now.extend(self._collect_closed_loop_clients_locked())
                for lp in list(self._loop_clients.keys()):
                    other_pool = self._loop_clients.pop(lp, {})
                    for client in other_pool.values():
                        if client.is_closed and id(client) not in self._client_exit_cbs:
                            continue
                        if self._inflight_counts.get(id(client), 0) > 0:
                            self._retired_clients[id(client)] = client
                        else:
                            to_schedule.append((lp, client))
            for cid, client in list(self._retired_clients.items()):
                if self._inflight_counts.get(cid, 0) <= 0:
                    self._retired_clients.pop(cid, None)
                    to_close_now.append(client)

        await self._flush_close_lists(to_schedule, to_close_now)

        with self._lock:
            pending_tasks = [t for t in self._bg_close_tasks if not t.done()]
            pending_futures = [f for f in self._bg_close_futures if not f.done()]
        cur_loop_tasks = (
            [t for t in pending_tasks if t.get_loop() is running_loop] if running_loop is not None else []
        )
        if cur_loop_tasks:
            try:
                await asyncio.wait_for(asyncio.gather(*cur_loop_tasks, return_exceptions=True), timeout=2.0)
            except (asyncio.TimeoutError, Exception) as exc:
                logger.warning("[agent-llm.router] 等待当前循环后台关闭任务超时或异常: %s", exc)
        if pending_futures:
            try:
                await asyncio.to_thread(concurrent.futures.wait, pending_futures, timeout=2.0)
            except Exception as exc:
                logger.warning("[agent-llm.router] 等待跨循环后台关闭任务超时或异常: %s", exc)

    async def _flush_close_lists(
        self,
        to_schedule: list[tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]],
        to_close_now: list[httpx.AsyncClient],
    ) -> None:
        for lp, client in to_schedule:
            if not self.schedule_loop_close(lp, client):
                to_close_now.append(client)
        for client in to_close_now:
            await self.safe_aclose_client(client)
