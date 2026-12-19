"""传输层指数退避瞬时重试与输出截断检测/翻倍重试原语。"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import httpx

from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.types import ChatOptions, ChatResponse, LlmMessage

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: 各供应商输出触及长度上限时的 finish_reason 归一化小写集合
TRUNCATED_FINISH_REASONS: frozenset[str] = frozenset({"length", "max_tokens", "max_output_tokens"})


@dataclass(frozen=True)
class RetryPolicy:
    """单模型传输层瞬时故障指数退避策略（默认仅调用 1 次，显式配置后启用退避）。"""

    max_attempts: int = 1
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 8.0
    retry_status_codes: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
    jitter_ratio: float = 0.25
    respect_retry_after: bool = True
    max_retry_after_seconds: float = 60.0

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError(f"RetryPolicy.max_attempts 必须为 >= 1 的整数，实际：{self.max_attempts!r}")
        if (
            not math.isfinite(self.base_delay_seconds)
            or not math.isfinite(self.max_delay_seconds)
            or not math.isfinite(self.max_retry_after_seconds)
            or self.base_delay_seconds < 0
            or self.max_delay_seconds < 0
            or self.max_retry_after_seconds < 0
        ):
            raise ValueError("RetryPolicy 退避延迟必须为有限非负数")
        if not math.isfinite(self.jitter_ratio) or not (0.0 <= self.jitter_ratio <= 1.0):
            raise ValueError(f"RetryPolicy.jitter_ratio 必须在 [0.0, 1.0] 之间，实际：{self.jitter_ratio!r}")


_TRANSPORT_ERROR_CODES = frozenset(
    {
        "LLM_TIMEOUT",
        "LLM_NETWORK_ERROR",
        "LLM_STREAM_ERROR",
        "LLM_STREAM_INVALID_JSON",
        "EMBEDDING_TIMEOUT",
        "EMBEDDING_NETWORK_ERROR",
        "TIMEOUT",
        "NETWORK_ERROR",
    }
)


def is_retryable_error(exc: BaseException, *, policy: RetryPolicy | None = None) -> bool:
    """判定异常是否属于值得重试的瞬时故障（超时/网络/可重试状态码）；确定性异常绝不重试。"""
    codes = policy.retry_status_codes if policy is not None else frozenset({408, 429, 500, 502, 503, 504})
    if isinstance(exc, LlmError):
        if not exc.retryable:
            return False
        if exc.status_code is not None and exc.error_code not in _TRANSPORT_ERROR_CODES:
            return exc.status_code in codes
        return True
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError, httpx.StreamError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in codes
    return False


def compute_backoff_delay(
    attempt: int,
    policy: RetryPolicy,
    exc: BaseException | None = None,
) -> float:
    """计算指数退避等待秒数（支持 Retry-After 头优先并叠加可控抖动，防重试惊群）。"""
    exp_delay = min(policy.base_delay_seconds * (2 ** max(0, attempt - 1)), policy.max_delay_seconds)
    cap = policy.max_delay_seconds
    if (
        policy.respect_retry_after
        and isinstance(exc, LlmError)
        and exc.retry_after is not None
        and math.isfinite(exc.retry_after)
        and exc.retry_after >= 0
    ):
        cap = max(policy.max_delay_seconds, policy.max_retry_after_seconds)
        base = min(max(exp_delay, exc.retry_after), cap)
    else:
        base = exp_delay

    if policy.jitter_ratio > 0 and base > 0:
        span = base * policy.jitter_ratio
        low = max(0.0, base - span)
        high = min(cap, base + span)
        return random.uniform(low, high)
    return base


def is_truncated(response: ChatResponse, *, max_tokens: int | None = None) -> bool:
    """判断响应是否被输出上限截断：除 finish_reason 外，传入 max_tokens 时若用量触顶亦判定为截断。

    说明：当工具调用参数写到一半触发 `max_tokens` 时，部分网关仍会将 `finish_reason` 误报为
    `tool_calls` 并自动补齐残缺 JSON，因此必须结合 `completion_tokens >= max_tokens` 双重校验。
    """
    reason = (response.finish_reason or "").strip().lower()
    if reason in TRUNCATED_FINISH_REASONS:
        return True
    return max_tokens is not None and max_tokens > 0 and response.usage.completion_tokens >= max_tokens


async def run_with_transient_retry(
    fn: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
) -> T:
    """在单次模型调用内执行指数退避重试，绝不吞 `asyncio.CancelledError`。"""
    sleep = sleep_fn or asyncio.sleep
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await fn()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if attempt >= policy.max_attempts or not is_retryable_error(exc, policy=policy):
                raise
            delay = compute_backoff_delay(attempt, policy, exc)
            logger.warning(
                "[agent_llm.retry] 调用第 %d/%d 次发生瞬时故障（%s），%.2fs 后重试：%s",
                attempt,
                policy.max_attempts,
                type(exc).__name__,
                delay,
                exc,
            )
            await sleep(delay)
    raise AssertionError("unreachable")


class SupportsChatComplete(Protocol):
    """支持 `complete(...)` 非流式对话调用的客户端协议。"""

    async def complete(
        self,
        messages: Sequence[LlmMessage | Any],
        *,
        tools: Sequence[dict[str, Any]] = (),
        options: ChatOptions | None = None,
    ) -> ChatResponse: ...


async def complete_with_truncation_retry(
    client: SupportsChatComplete,
    messages: Sequence[LlmMessage | Any],
    *,
    options: ChatOptions,
    tools: Sequence[dict[str, Any]] = (),
    max_truncation_retries: int = 1,
    max_tokens_cap: int = 32_768,
) -> ChatResponse:
    """当输出被 `max_tokens` 截断且当前上限低于 `max_tokens_cap` 时，自动翻倍预算后重呼一次或多次。"""
    cur_options = options
    resp: ChatResponse = await client.complete(messages, tools=tools, options=cur_options)
    if cur_options.max_tokens is None or max_truncation_retries <= 0:
        return resp

    retries_left = max_truncation_retries
    while (
        retries_left > 0
        and cur_options.max_tokens is not None
        and cur_options.max_tokens < max_tokens_cap
        and is_truncated(resp, max_tokens=cur_options.max_tokens)
    ):
        next_limit = min(cur_options.max_tokens * 2, max_tokens_cap)
        if next_limit <= cur_options.max_tokens:
            break
        logger.warning(
            "[agent_llm.retry] 响应疑似触顶截断（finish_reason=%r, completion_tokens=%d, max_tokens=%d），"
            "翻倍提升至 %d 重试",
            resp.finish_reason,
            resp.usage.completion_tokens,
            cur_options.max_tokens,
            next_limit,
        )
        cur_options = dataclasses.replace(cur_options, max_tokens=next_limit)
        resp = await client.complete(messages, tools=tools, options=cur_options)
        retries_left -= 1
    return resp
