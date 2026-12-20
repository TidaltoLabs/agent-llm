"""绑定槽位或模型的四类强类型路由客户端（从 router.py 拆分并合并公共链路/重试逻辑）。"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from tidaltolabs.agent_llm.errors import LlmError, SlotNotFoundError
from tidaltolabs.agent_llm.interceptors import (
    CallOperation,
    LlmCallContext,
    LlmCallOutcome,
    build_call_context,
    dispatch_after_call,
    dispatch_before_call,
    dispatch_error,
    push_current_call_id,
    reset_current_call_id,
)
from tidaltolabs.agent_llm.retry import (
    RetryPolicy,
    compute_backoff_delay,
    is_retryable_error,
    run_with_transient_retry,
)
from tidaltolabs.agent_llm.types import (
    ChatOptions,
    ChatResponse,
    ChatStreamChunk,
    DecisionQuestion,
    DecisionResult,
    EmbeddingResult,
    LlmMessage,
    ModelKind,
    ModelSpec,
    PingResult,
    ProviderConfig,
    RerankItem,
    RerankResult,
    TokenUsage,
)

if TYPE_CHECKING:
    from tidaltolabs.agent_llm.router import LlmRouter

_T = TypeVar("_T")
_R = TypeVar("_R", DecisionResult, RerankResult)

_DECISION_RETRY_CODES: frozenset[str] = frozenset(
    {"DECISION_TIMEOUT", "DECISION_NETWORK_ERROR", "DECISION_UPSTREAM_ERROR"}
)
_RERANK_RETRY_CODES: frozenset[str] = frozenset({"RERANK_TIMEOUT", "RERANK_NETWORK_ERROR"})


def _is_retryable_slot_error_code(
    error_code: str,
    *,
    prefix: str,
    transient_codes: frozenset[str],
    retry_status_codes: frozenset[int],
) -> bool:
    """统一判断 DecisionResult / RerankResult 返回的 error_code 是否属于可重试瞬时故障。"""
    if error_code in transient_codes:
        return True
    if not error_code.startswith(prefix):
        return False
    suffix = error_code[len(prefix) :]
    return suffix.isascii() and suffix.isdigit() and int(suffix) in retry_status_codes


def _is_router_closed(exc: Exception) -> bool:
    return isinstance(exc, LlmError) and exc.error_code == "ROUTER_CLOSED"


def _elapsed_ms(started_monotonic: float) -> int:
    return int((time.monotonic() - started_monotonic) * 1000)


def _error_outcome(
    ctx: LlmCallContext,
    exc: BaseException,
    *,
    fallback_used: bool,
    ttft_ms: int | None = None,
    model: str | None = None,
    api: str | None = None,
    usage: TokenUsage | None = None,
    finish_reason: str | None = None,
) -> LlmCallOutcome:
    is_cancelled = isinstance(exc, asyncio.CancelledError)
    err_code = "CANCELLED" if is_cancelled else str(getattr(exc, "error_code", type(exc).__name__))
    return LlmCallOutcome(
        ok=False,
        cancelled=is_cancelled,
        latency_ms=_elapsed_ms(ctx.started_monotonic),
        ttft_ms=ttft_ms,
        model=model or ctx.model,
        provider=ctx.provider,
        slot=ctx.slot,
        api=api or ctx.api,
        usage=usage,
        cached_tokens=usage.cached_tokens if usage is not None else 0,
        finish_reason=finish_reason,
        error_code=err_code,
        fallback_used=fallback_used,
    )


async def _run_chain_with_retry(
    router: LlmRouter,
    chain: list[tuple[ProviderConfig, ModelSpec]],
    *,
    policy: RetryPolicy,
    get_adapter: Callable[[str], Any],
    call_adapter: Callable[[Any, Any, ProviderConfig, ModelSpec], Awaitable[_T]],
    kind: ModelKind,
    operation: CallOperation,
    target: str,
    slot: str | None,
    make_outcome: Callable[[LlmCallContext, _T, bool], LlmCallOutcome],
) -> _T:
    """在 Chat.complete 与 Embedding.embed 间共用的降级链、指数退避与单次 attempt 拦截器执行器。"""
    interceptors = router._interceptors
    error_policy = router._interceptor_error_policy
    sleep = router._sleep_fn
    if not interceptors:
        # 零拦截器零开销快路径
        last_exc: Exception | None = None
        for idx, (provider, model) in enumerate(chain):
            adapter = get_adapter(model.api)

            async def _call_one(
                _adapter: Any = adapter,
                _provider: ProviderConfig = provider,
                _model: ModelSpec = model,
            ) -> _T:
                async with router._borrow_http_client(_provider) as client:
                    return await call_adapter(_adapter, client, _provider, _model)

            try:
                return await run_with_transient_retry(_call_one, policy=policy, sleep_fn=sleep)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if _is_router_closed(exc):
                    raise
                last_exc = exc
                if idx == len(chain) - 1:
                    raise
        assert last_exc is not None
        raise last_exc

    eff_sleep = sleep or asyncio.sleep
    last_exc = None
    for idx, (provider, model) in enumerate(chain):
        adapter = get_adapter(model.api)
        fallback_used = idx > 0
        for attempt in range(1, policy.max_attempts + 1):
            ctx = build_call_context(
                kind=kind,
                operation=operation,
                target=target,
                slot=slot,
                model_id=model.id,
                model=model.model_name,
                provider=provider.id,
                api=model.api,
                attempt=attempt,
                chain_index=idx,
                stream=False,
            )
            token = push_current_call_id(ctx.call_id)
            caught_cancelled: asyncio.CancelledError | None = None
            caught_exc: Exception | None = None
            caught_base_exc: BaseException | None = None
            result: _T | None = None
            try:
                await dispatch_before_call(interceptors, ctx, error_policy=error_policy)
                try:
                    async with router._borrow_http_client(provider) as client:
                        result = await call_adapter(adapter, client, provider, model)
                except asyncio.CancelledError as exc:
                    caught_cancelled = exc
                except Exception as exc:
                    caught_exc = exc
                except BaseException as exc:
                    caught_base_exc = exc
            finally:
                reset_current_call_id(token)

            if caught_base_exc is not None:
                await dispatch_error(
                    interceptors,
                    ctx,
                    caught_base_exc,
                    _error_outcome(ctx, caught_base_exc, fallback_used=fallback_used),
                    error_policy=error_policy,
                )
                raise caught_base_exc
            if caught_cancelled is not None:
                await dispatch_error(
                    interceptors,
                    ctx,
                    caught_cancelled,
                    _error_outcome(ctx, caught_cancelled, fallback_used=fallback_used),
                    error_policy=error_policy,
                )
                raise caught_cancelled
            if caught_exc is not None:
                await dispatch_error(
                    interceptors,
                    ctx,
                    caught_exc,
                    _error_outcome(ctx, caught_exc, fallback_used=fallback_used),
                    error_policy=error_policy,
                )
                if _is_router_closed(caught_exc):
                    raise caught_exc
                last_exc = caught_exc
                if attempt < policy.max_attempts and is_retryable_error(caught_exc, policy=policy):
                    await eff_sleep(compute_backoff_delay(attempt, policy, exc=caught_exc))
                    continue
                if idx == len(chain) - 1:
                    raise caught_exc
                break

            assert result is not None
            await dispatch_after_call(
                interceptors,
                ctx,
                make_outcome(ctx, result, fallback_used),
                error_policy=error_policy,
            )
            return result
    assert last_exc is not None
    raise last_exc


async def _run_failover_slot(
    router: LlmRouter,
    chain: list[tuple[ProviderConfig, ModelSpec]],
    *,
    policy: RetryPolicy,
    get_adapter: Callable[[str], Any],
    call_adapter: Callable[[Any, Any, ProviderConfig, ModelSpec], Awaitable[_R]],
    is_success: Callable[[_R, ModelSpec, int], bool],
    make_error: Callable[[str, str], _R],
    exception_code: str,
    retry_prefix: str,
    transient_codes: frozenset[str],
    default_error_code: str,
    kind: ModelKind,
    operation: CallOperation,
    slot: str,
    make_outcome: Callable[[LlmCallContext, _R, bool], LlmCallOutcome],
) -> _R:
    """在 Decision 与 Rerank 间共用的带重试、ROUTER_CLOSED 透传与拦截器降级执行器。"""
    interceptors = router._interceptors
    error_policy = router._interceptor_error_policy
    sleep = router._sleep_fn or asyncio.sleep
    last_res = make_error(default_error_code, "")
    router_closed = False
    for idx, (provider, model) in enumerate(chain):
        adapter = get_adapter(model.api)
        fallback_used = idx > 0
        for attempt in range(1, policy.max_attempts + 1):
            if not interceptors:
                # 零拦截器零开销快路径
                try:
                    async with router._borrow_http_client(provider) as client:
                        res = await call_adapter(adapter, client, provider, model)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if _is_router_closed(exc):
                        last_res = make_error("ROUTER_CLOSED", model.model_name)
                        router_closed = True
                        break
                    last_res = make_error(exception_code, model.model_name)
                    if attempt < policy.max_attempts and is_retryable_error(exc, policy=policy):
                        await sleep(compute_backoff_delay(attempt, policy, exc=exc))
                        continue
                    break
            else:
                ctx = build_call_context(
                    kind=kind,
                    operation=operation,
                    target=slot,
                    slot=slot,
                    model_id=model.id,
                    model=model.model_name,
                    provider=provider.id,
                    api=model.api,
                    attempt=attempt,
                    chain_index=idx,
                    stream=False,
                )
                token = push_current_call_id(ctx.call_id)
                caught_cancelled: asyncio.CancelledError | None = None
                caught_exc: Exception | None = None
                caught_base_exc: BaseException | None = None
                res_opt: _R | None = None
                try:
                    await dispatch_before_call(interceptors, ctx, error_policy=error_policy)
                    try:
                        async with router._borrow_http_client(provider) as client:
                            res_opt = await call_adapter(adapter, client, provider, model)
                    except asyncio.CancelledError as exc:
                        caught_cancelled = exc
                    except Exception as exc:
                        caught_exc = exc
                    except BaseException as exc:
                        caught_base_exc = exc
                finally:
                    reset_current_call_id(token)

                if caught_base_exc is not None:
                    await dispatch_error(
                        interceptors,
                        ctx,
                        caught_base_exc,
                        _error_outcome(ctx, caught_base_exc, fallback_used=fallback_used),
                        error_policy=error_policy,
                    )
                    raise caught_base_exc
                if caught_cancelled is not None:
                    await dispatch_error(
                        interceptors,
                        ctx,
                        caught_cancelled,
                        _error_outcome(ctx, caught_cancelled, fallback_used=fallback_used),
                        error_policy=error_policy,
                    )
                    raise caught_cancelled
                if caught_exc is not None:
                    await dispatch_error(
                        interceptors,
                        ctx,
                        caught_exc,
                        _error_outcome(ctx, caught_exc, fallback_used=fallback_used),
                        error_policy=error_policy,
                    )
                    if _is_router_closed(caught_exc):
                        last_res = make_error("ROUTER_CLOSED", model.model_name)
                        router_closed = True
                        break
                    last_res = make_error(exception_code, model.model_name)
                    if attempt < policy.max_attempts and is_retryable_error(caught_exc, policy=policy):
                        await sleep(compute_backoff_delay(attempt, policy, exc=caught_exc))
                        continue
                    break
                assert res_opt is not None
                res = res_opt
                await dispatch_after_call(
                    interceptors,
                    ctx,
                    make_outcome(ctx, res, fallback_used),
                    error_policy=error_policy,
                )

            if is_success(res, model, len(chain)):
                return res
            last_res = res
            if (
                model.api != "noop"
                and attempt < policy.max_attempts
                and _is_retryable_slot_error_code(
                    res.error_code,
                    prefix=retry_prefix,
                    transient_codes=transient_codes,
                    retry_status_codes=policy.retry_status_codes,
                )
            ):
                await sleep(compute_backoff_delay(attempt, policy))
                continue
            break
        if router_closed:
            break
    return last_res


class _RoutedClientBase:
    """四类强类型路由客户端公共基类，统一封装目标与降级链解析及探活。"""

    _expected_kind: ModelKind

    def __init__(self, router: LlmRouter, target: str, *, is_slot: bool = True) -> None:
        self._router = router
        self._target = target
        self._is_slot = is_slot

    def _resolve_chain(self) -> tuple[list[tuple[ProviderConfig, ModelSpec]], bool]:
        return self._router._resolve_chain(self._target, expected_kind=self._expected_kind, is_slot=self._is_slot)

    @property
    def model(self) -> ModelSpec:
        """返回当前目标主模型的 ModelSpec。"""
        chain, _ = self._resolve_chain()
        return chain[0][1]

    async def ping(self, *, timeout_sec: float | None = None) -> PingResult:
        """探测当前绑定槽位或模型的 `/models` 可用性（Fail-Open，绝不回传凭据）。"""
        if self._is_slot:
            return await self._router.ping(self._target, is_slot=True, timeout_sec=timeout_sec)
        provider, model = self._router._resolve_model_pair(self._target, self._expected_kind)
        return await self._router._ping_pair(provider, model, timeout_sec=timeout_sec)


class RoutedChatClient(_RoutedClientBase):
    """绑定具体槽位或模型的强类型 Chat 客户端。"""

    _expected_kind: ModelKind = "chat"

    async def stream(
        self,
        messages: Sequence[LlmMessage | Any],
        *,
        tools: Sequence[dict[str, Any]] = (),
        options: ChatOptions | None = None,
        disable_retry: bool = False,
    ) -> AsyncIterator[ChatStreamChunk]:
        """以流式方式执行对话调用，已吐字后绝不静默切换模型拼接。"""
        chain, _ = self._resolve_chain()
        policy = RetryPolicy(max_attempts=1) if disable_retry else self._router.retry_policy
        sleep = self._router._sleep_fn or asyncio.sleep
        interceptors = self._router._interceptors
        error_policy = self._router._interceptor_error_policy
        slot_val = self._target if self._is_slot else None
        last_exc: Exception | None = None
        for idx, (provider, model) in enumerate(chain):
            adapter = self._router.wire_registry.get_chat(model.api)
            fallback_used = idx > 0
            for attempt in range(1, policy.max_attempts + 1):
                emitted_any = False
                if not interceptors:
                    # 零拦截器零开销快路径
                    raw_iter_fast: AsyncIterator[ChatStreamChunk] | None = None
                    stream_exhausted_fast = False
                    try:
                        async with self._router._borrow_http_client(provider) as client:
                            raw_iter_fast = adapter.stream(
                                client=client,
                                provider=provider,
                                model=model,
                                messages=messages,
                                tools=tools,
                                options=options,
                            )
                            try:
                                async for chunk in raw_iter_fast:
                                    emitted_any = True
                                    yield chunk
                                stream_exhausted_fast = True
                            finally:
                                if raw_iter_fast is not None and not stream_exhausted_fast:
                                    aclose_fast = getattr(raw_iter_fast, "aclose", None)
                                    if callable(aclose_fast):
                                        try:
                                            await aclose_fast()
                                        except Exception:
                                            pass
                        return
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        if _is_router_closed(exc):
                            raise
                        last_exc = exc
                        if emitted_any:
                            raise
                        if attempt < policy.max_attempts and is_retryable_error(exc, policy=policy):
                            await sleep(compute_backoff_delay(attempt, policy=policy, exc=exc))
                            continue
                        if idx == len(chain) - 1:
                            raise
                        break

                ctx = build_call_context(
                    kind="chat",
                    operation="stream",
                    target=self._target,
                    slot=slot_val,
                    model_id=model.id,
                    model=model.model_name,
                    provider=provider.id,
                    api=model.api,
                    attempt=attempt,
                    chain_index=idx,
                    stream=True,
                )
                ttft_ms: int | None = None
                final_usage: TokenUsage | None = None
                final_finish: str | None = None
                final_model = model.model_name
                final_api = model.api
                completed_normally = False
                before_ok = False
                caught_cancelled: asyncio.CancelledError | None = None
                caught_exc: Exception | None = None
                caught_base_exc: BaseException | None = None
                raw_iter: AsyncIterator[ChatStreamChunk] | None = None
                stream_exhausted = False
                # 绝不跨 yield 持有 CURRENT_CALL_ID：仅在 before 钩子与每次底层拉取周围局部 push/reset
                before_token = push_current_call_id(ctx.call_id)
                try:
                    await dispatch_before_call(interceptors, ctx, error_policy=error_policy)
                    before_ok = True
                finally:
                    reset_current_call_id(before_token)
                try:
                    try:
                        async with self._router._borrow_http_client(provider) as client:
                            init_token = push_current_call_id(ctx.call_id)
                            try:
                                raw_iter = adapter.stream(
                                    client=client,
                                    provider=provider,
                                    model=model,
                                    messages=messages,
                                    tools=tools,
                                    options=options,
                                )
                            finally:
                                reset_current_call_id(init_token)
                            try:
                                while True:
                                    step_token = push_current_call_id(ctx.call_id)
                                    try:
                                        chunk = await raw_iter.__anext__()
                                    except StopAsyncIteration:
                                        stream_exhausted = True
                                        break
                                    finally:
                                        reset_current_call_id(step_token)
                                    if ttft_ms is None and chunk.kind != "done":
                                        ttft_ms = _elapsed_ms(ctx.started_monotonic)
                                    if chunk.kind == "done":
                                        final_usage = chunk.usage
                                        final_finish = chunk.finish_reason
                                        if chunk.model:
                                            final_model = chunk.model
                                        if chunk.api:
                                            final_api = chunk.api
                                    emitted_any = True
                                    yield chunk
                            finally:
                                # 提前退出/中止/异常时尽力关闭底层异步迭代器，确保 HTTP 流及时回收
                                if raw_iter is not None and not stream_exhausted:
                                    aclose_fn = getattr(raw_iter, "aclose", None)
                                    if callable(aclose_fn):
                                        try:
                                            await aclose_fn()
                                        except Exception:
                                            pass
                        completed_normally = True
                    except asyncio.CancelledError as exc:
                        caught_cancelled = exc
                    except Exception as exc:
                        caught_exc = exc
                    except BaseException as exc:
                        if isinstance(exc, GeneratorExit):
                            raise
                        caught_base_exc = exc
                finally:
                    # 提前 break / aclose()（GeneratorExit）时绝不 yield，仅安全异步触发 aborted=True 的 on_after_call
                    if (
                        before_ok
                        and not completed_normally
                        and caught_cancelled is None
                        and caught_exc is None
                        and caught_base_exc is None
                    ):
                        aborted_outcome = LlmCallOutcome(
                            ok=False,
                            aborted=True,
                            latency_ms=_elapsed_ms(ctx.started_monotonic),
                            ttft_ms=ttft_ms,
                            model=final_model,
                            provider=provider.id,
                            slot=ctx.slot,
                            api=final_api,
                            usage=final_usage,
                            cached_tokens=final_usage.cached_tokens if final_usage is not None else 0,
                            finish_reason=final_finish,
                            fallback_used=fallback_used,
                        )
                        await dispatch_after_call(interceptors, ctx, aborted_outcome, error_policy=error_policy)

                if caught_base_exc is not None:
                    await dispatch_error(
                        interceptors,
                        ctx,
                        caught_base_exc,
                        _error_outcome(
                            ctx,
                            caught_base_exc,
                            fallback_used=fallback_used,
                            ttft_ms=ttft_ms,
                            model=final_model,
                            api=final_api,
                            usage=final_usage,
                            finish_reason=final_finish,
                        ),
                        error_policy=error_policy,
                    )
                    raise caught_base_exc
                if caught_cancelled is not None:
                    await dispatch_error(
                        interceptors,
                        ctx,
                        caught_cancelled,
                        _error_outcome(
                            ctx,
                            caught_cancelled,
                            fallback_used=fallback_used,
                            ttft_ms=ttft_ms,
                            model=final_model,
                            api=final_api,
                            usage=final_usage,
                            finish_reason=final_finish,
                        ),
                        error_policy=error_policy,
                    )
                    raise caught_cancelled
                if caught_exc is not None:
                    last_exc = caught_exc
                    await dispatch_error(
                        interceptors,
                        ctx,
                        caught_exc,
                        _error_outcome(
                            ctx,
                            caught_exc,
                            fallback_used=fallback_used,
                            ttft_ms=ttft_ms,
                            model=final_model,
                            api=final_api,
                            usage=final_usage,
                            finish_reason=final_finish,
                        ),
                        error_policy=error_policy,
                    )
                    if _is_router_closed(caught_exc) or emitted_any:
                        raise caught_exc
                    if attempt < policy.max_attempts and is_retryable_error(caught_exc, policy=policy):
                        await sleep(compute_backoff_delay(attempt, policy=policy, exc=caught_exc))
                        continue
                    if idx == len(chain) - 1:
                        raise caught_exc
                    break

                ok_outcome = LlmCallOutcome(
                    ok=True,
                    latency_ms=_elapsed_ms(ctx.started_monotonic),
                    ttft_ms=ttft_ms,
                    model=final_model,
                    provider=provider.id,
                    slot=ctx.slot,
                    api=final_api,
                    usage=final_usage,
                    cached_tokens=final_usage.cached_tokens if final_usage is not None else 0,
                    finish_reason=final_finish,
                    fallback_used=fallback_used,
                )
                await dispatch_after_call(interceptors, ctx, ok_outcome, error_policy=error_policy)
                return
        if last_exc is not None:
            raise last_exc

    async def complete(
        self,
        messages: Sequence[LlmMessage | Any],
        *,
        tools: Sequence[dict[str, Any]] = (),
        options: ChatOptions | None = None,
        disable_retry: bool = False,
    ) -> ChatResponse:
        """以非流式方式执行对话调用，支持指数退避与降级链切换。"""
        chain, _ = self._resolve_chain()
        policy = RetryPolicy(max_attempts=1) if disable_retry else self._router.retry_policy
        return await _run_chain_with_retry(
            self._router,
            chain,
            policy=policy,
            get_adapter=self._router.wire_registry.get_chat,
            call_adapter=lambda adapter, client, provider, model: adapter.complete(
                client=client,
                provider=provider,
                model=model,
                messages=messages,
                tools=tools,
                options=options,
            ),
            kind="chat",
            operation="complete",
            target=self._target,
            slot=self._target if self._is_slot else None,
            make_outcome=lambda ctx, resp, fb: LlmCallOutcome(
                ok=True,
                latency_ms=_elapsed_ms(ctx.started_monotonic),
                model=resp.model or ctx.model,
                provider=ctx.provider,
                slot=ctx.slot,
                api=resp.api or ctx.api,
                usage=resp.usage,
                cached_tokens=resp.usage.cached_tokens,
                finish_reason=resp.finish_reason,
                fallback_used=fb,
                raw_result=resp,
            ),
        )


class RoutedDecisionClient(_RoutedClientBase):
    """绑定槽位的强类型 Decision 客户端（内置 primary -> fallback -> fail_open）。"""

    _expected_kind: ModelKind = "decision"

    def __init__(self, router: LlmRouter, slot: str) -> None:
        super().__init__(router, slot, is_slot=True)
        self._slot = slot

    @property
    def is_ready(self) -> bool:
        """判断当前决策槽位是否配置了至少一个非 noop 的可用模型。"""
        try:
            chain, _ = self._resolve_chain()
            return any(m.api != "noop" for _, m in chain)
        except Exception:
            return False

    async def decide(
        self,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, DecisionQuestion],
        *,
        min_label_mass: float | None = None,
        timeout_sec: float | None = None,
        disable_retry: bool = False,
    ) -> DecisionResult:
        """执行 System 1 决策评估，按策略完成重试、降级与 Fail-Open。"""
        try:
            chain, fail_open = self._resolve_chain()
        except SlotNotFoundError:
            return DecisionResult(ok=False, error_code="DECISION_SLOT_UNCONFIGURED")

        policy = RetryPolicy(max_attempts=1) if disable_retry else self._router.retry_policy
        last_res = await _run_failover_slot(
            self._router,
            chain,
            policy=policy,
            get_adapter=self._router.wire_registry.get_decision,
            call_adapter=lambda adapter, client, provider, model: adapter.decide(
                client=client,
                provider=provider,
                model=model,
                state=state,
                questions=questions,
                min_label_mass=min_label_mass,
                router_resolver=self._router.chat_by_model,
                timeout_sec=timeout_sec,
            ),
            is_success=lambda res, _model, _chain_len: res.ok,
            make_error=lambda code, model_name: DecisionResult(ok=False, error_code=code, model=model_name),
            exception_code="DECISION_ADAPTER_EXCEPTION",
            retry_prefix="DECISION_HTTP_",
            transient_codes=_DECISION_RETRY_CODES,
            default_error_code="DECISION_FAILED",
            kind="decision",
            operation="decide",
            slot=self._slot,
            make_outcome=lambda ctx, res, fb: LlmCallOutcome(
                ok=res.ok,
                latency_ms=_elapsed_ms(ctx.started_monotonic),
                model=res.model or ctx.model,
                provider=ctx.provider,
                slot=ctx.slot,
                api=ctx.api,
                usage=(
                    TokenUsage(prompt_tokens=res.input_tokens, total_tokens=res.input_tokens)
                    if res.input_tokens
                    else None
                ),
                error_code=res.error_code or None,
                fallback_used=fb,
                raw_result=res,
            ),
        )
        if last_res.ok:
            return last_res
        if not fail_open:
            raise LlmError(last_res.error_code or "DECISION_FAILED", "所有决策模型链路均执行失败")
        return last_res


class RoutedEmbeddingClient(_RoutedClientBase):
    """绑定槽位的强类型 Embedding 客户端。"""

    _expected_kind: ModelKind = "embedding"

    def __init__(self, router: LlmRouter, slot: str) -> None:
        super().__init__(router, slot, is_slot=True)
        self._slot = slot

    async def embed(
        self,
        texts: Sequence[str],
        *,
        dimensions: int | None = None,
        disable_retry: bool = False,
    ) -> EmbeddingResult:
        """调用向量槽位生成文本嵌入向量，支持瞬时重试与降级链。"""
        chain, _ = self._resolve_chain()
        policy = RetryPolicy(max_attempts=1) if disable_retry else self._router.retry_policy
        return await _run_chain_with_retry(
            self._router,
            chain,
            policy=policy,
            get_adapter=self._router.wire_registry.get_embedding,
            call_adapter=lambda adapter, client, provider, model: adapter.embed(
                client=client,
                provider=provider,
                model=model,
                texts=texts,
                dimensions=dimensions,
            ),
            kind="embedding",
            operation="embed",
            target=self._slot,
            slot=self._slot,
            make_outcome=lambda ctx, res, fb: LlmCallOutcome(
                ok=res.ok,
                latency_ms=_elapsed_ms(ctx.started_monotonic),
                model=res.model or ctx.model,
                provider=ctx.provider,
                slot=ctx.slot,
                api=ctx.api,
                usage=res.usage,
                cached_tokens=res.usage.cached_tokens,
                error_code=res.error_code or None,
                fallback_used=fb,
                raw_result=res,
            ),
        )


class RoutedRerankClient(_RoutedClientBase):
    """绑定槽位的强类型 Rerank 客户端（支持降级链与 Fail-Open 原序返回）。"""

    _expected_kind: ModelKind = "rerank"

    def __init__(self, router: LlmRouter, slot: str) -> None:
        super().__init__(router, slot, is_slot=True)
        self._slot = slot

    @staticmethod
    def _fallback_result(documents: Sequence[str], top_n: int | None, error_code: str) -> RerankResult:
        limit = len(documents) if top_n is None else max(0, min(top_n, len(documents)))
        return RerankResult(
            ok=True,
            items=tuple(RerankItem(index=i, score=0.0, document=documents[i]) for i in range(limit)),
            error_code=error_code,
            fallback_used=True,
        )

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
        disable_retry: bool = False,
    ) -> RerankResult:
        """执行重排调用，按策略完成重试、降级与 Fail-Open 原序回退。"""
        try:
            chain, fail_open = self._resolve_chain()
        except SlotNotFoundError:
            return self._fallback_result(documents, top_n, "RERANK_SLOT_UNCONFIGURED")

        policy = RetryPolicy(max_attempts=1) if disable_retry else self._router.retry_policy
        last_res = await _run_failover_slot(
            self._router,
            chain,
            policy=policy,
            get_adapter=self._router.wire_registry.get_rerank,
            call_adapter=lambda adapter, client, provider, model: adapter.rerank(
                client=client,
                provider=provider,
                model=model,
                query=query,
                documents=documents,
                top_n=top_n,
            ),
            is_success=lambda res, model, chain_len: res.ok and (
                not res.fallback_used or (model.api == "noop" and chain_len == 1)
            ),
            make_error=lambda code, model_name: RerankResult(ok=False, error_code=code, model=model_name),
            exception_code="RERANK_ADAPTER_EXCEPTION",
            retry_prefix="RERANK_HTTP_",
            transient_codes=_RERANK_RETRY_CODES,
            default_error_code="RERANK_FAILED",
            kind="rerank",
            operation="rerank",
            slot=self._slot,
            make_outcome=lambda ctx, res, fb: LlmCallOutcome(
                ok=res.ok,
                latency_ms=_elapsed_ms(ctx.started_monotonic),
                model=res.model or ctx.model,
                provider=ctx.provider,
                slot=ctx.slot,
                api=ctx.api,
                error_code=res.error_code or None,
                fallback_used=bool(fb or res.fallback_used),
                raw_result=res,
            ),
        )
        if last_res.ok and (not last_res.fallback_used or (len(chain) == 1 and chain[0][1].api == "noop")):
            return last_res
        if not fail_open:
            raise LlmError(last_res.error_code or "RERANK_FAILED", "所有精排模型链路均执行失败")
        return self._fallback_result(documents, top_n, last_res.error_code)
