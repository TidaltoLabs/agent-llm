"""统一 LLM 调用拦截器契约与异步上下文 `parent_call_id` 追踪原语。"""

from __future__ import annotations

import contextvars
import inspect
import logging
import time
import uuid
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from tidaltolabs.agent_llm.types import ModelKind, TokenUsage

logger = logging.getLogger(__name__)

InterceptorErrorPolicy = Literal["log", "raise"]
CallOperation = Literal["stream", "complete", "decide", "embed", "rerank"]

#: 当前协程调用栈中正在执行的 LLM 调用 call_id（用于嵌套桥接调用关联 parent_call_id）
CURRENT_CALL_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agent_llm_current_call_id",
    default=None,
)


def get_current_call_id() -> str | None:
    """读取当前协程上下文中正在执行的调用 `call_id`（无外层调用时返回 None）。"""
    return CURRENT_CALL_ID.get()


def push_current_call_id(call_id: str) -> contextvars.Token[str | None]:
    """将当前调用的 `call_id` 压入上下文变量，返回用于安全恢复的 Token。"""
    return CURRENT_CALL_ID.set(call_id)


def reset_current_call_id(token: contextvars.Token[str | None]) -> None:
    """安全恢复上下文变量，兼容异步生成器在不同 Task/Context 下关闭的场景。"""
    try:
        CURRENT_CALL_ID.reset(token)
    except ValueError:
        pass


@dataclass(frozen=True, kw_only=True)
class LlmCallContext:
    """单次实际发包 attempt 的只读调用上下文。"""

    call_id: str
    kind: ModelKind
    operation: CallOperation
    target: str
    slot: str | None = None
    model_id: str
    model: str
    provider: str
    api: str
    attempt: int = 1
    chain_index: int = 0
    stream: bool = False
    started_monotonic: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    parent_call_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, kw_only=True)
class LlmCallOutcome:
    """单次实际发包 attempt 的终态观测结果（供计费、审计与链路追踪使用）。"""

    ok: bool
    cancelled: bool = False
    aborted: bool = False
    latency_ms: int = 0
    ttft_ms: int | None = None
    model: str = ""
    provider: str = ""
    slot: str | None = None
    api: str = ""
    usage: TokenUsage | None = None
    cached_tokens: int = 0
    finish_reason: str | None = None
    error_code: str | None = None
    fallback_used: bool = False
    raw_result: Any = None


@runtime_checkable
class LlmCallInterceptor(Protocol):
    """LLM 单次 attempt 生命周期拦截器协议（允许仅实现部分钩子，支持同步与异步）。"""

    def on_before_call(self, ctx: LlmCallContext) -> Awaitable[None] | None: ...

    def on_after_call(self, ctx: LlmCallContext, outcome: LlmCallOutcome) -> Awaitable[None] | None: ...

    def on_error(
        self,
        ctx: LlmCallContext,
        exc: BaseException,
        outcome: LlmCallOutcome,
    ) -> Awaitable[None] | None: ...


def build_call_context(
    *,
    kind: ModelKind,
    operation: CallOperation,
    target: str,
    slot: str | None,
    model_id: str,
    model: str,
    provider: str,
    api: str,
    attempt: int,
    chain_index: int,
    stream: bool,
    metadata: Mapping[str, Any] | None = None,
) -> LlmCallContext:
    """构建带唯一 `call_id` 与自动继承 `parent_call_id` 的单次调用上下文。"""
    return LlmCallContext(
        call_id=uuid.uuid4().hex,
        kind=kind,
        operation=operation,
        target=target,
        slot=slot,
        model_id=model_id,
        model=model,
        provider=provider,
        api=api,
        attempt=attempt,
        chain_index=chain_index,
        stream=stream,
        started_monotonic=time.monotonic(),
        metadata=dict(metadata) if metadata else {},
        parent_call_id=get_current_call_id(),
    )


async def _invoke_hook(
    interceptor: Any,
    hook_name: str,
    args: tuple[Any, ...],
    *,
    error_policy: InterceptorErrorPolicy,
) -> None:
    """安全调用单个拦截器钩子（允许缺失实现，支持同步与异步返回值）。"""
    hook = getattr(interceptor, hook_name, None)
    if not callable(hook):
        return
    try:
        res = hook(*args)
        if inspect.isawaitable(res):
            await res
    except Exception as exc:
        if error_policy == "raise":
            raise
        logger.warning(
            "[agent-llm.interceptor] 拦截器 %r.%s 执行异常已隔离: %s",
            interceptor,
            hook_name,
            exc,
            exc_info=True,
        )


async def dispatch_before_call(
    interceptors: Sequence[LlmCallInterceptor],
    ctx: LlmCallContext,
    *,
    error_policy: InterceptorErrorPolicy = "log",
) -> None:
    """按注册正序触发 `on_before_call`。"""
    for interceptor in interceptors:
        await _invoke_hook(interceptor, "on_before_call", (ctx,), error_policy=error_policy)


async def dispatch_after_call(
    interceptors: Sequence[LlmCallInterceptor],
    ctx: LlmCallContext,
    outcome: LlmCallOutcome,
    *,
    error_policy: InterceptorErrorPolicy = "log",
) -> None:
    """按洋葱模型逆序触发 `on_after_call`。"""
    for interceptor in reversed(interceptors):
        await _invoke_hook(interceptor, "on_after_call", (ctx, outcome), error_policy=error_policy)


async def dispatch_error(
    interceptors: Sequence[LlmCallInterceptor],
    ctx: LlmCallContext,
    exc: BaseException,
    outcome: LlmCallOutcome,
    *,
    error_policy: InterceptorErrorPolicy = "log",
) -> None:
    """按洋葱模型逆序触发 `on_error`。"""
    for interceptor in reversed(interceptors):
        await _invoke_hook(interceptor, "on_error", (ctx, exc, outcome), error_policy=error_policy)


__all__ = [
    "CURRENT_CALL_ID",
    "CallOperation",
    "InterceptorErrorPolicy",
    "LlmCallContext",
    "LlmCallInterceptor",
    "LlmCallOutcome",
    "build_call_context",
    "dispatch_after_call",
    "dispatch_before_call",
    "dispatch_error",
    "get_current_call_id",
    "push_current_call_id",
    "reset_current_call_id",
]
