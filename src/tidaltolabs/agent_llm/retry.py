"""传输层指数退避瞬时重试与输出截断检测/翻倍重试原语。"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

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
    retry_status_codes: frozenset[int] = frozenset({429, 500, 502, 503, 504})

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError(f"RetryPolicy.max_attempts 必须 >= 1，实际：{self.max_attempts}")
        if self.base_delay_seconds < 0 or self.max_delay_seconds < 0:
            raise ValueError("RetryPolicy 退避延迟不可为负数")


def is_retryable_error(exc: BaseException, *, policy: RetryPolicy | None = None) -> bool:
    """判定异常是否属于值得重试的瞬时故障（超时/网络/429/5xx）；普通 4xx 确定性错误绝不重试。"""
    codes = policy.retry_status_codes if policy is not None else frozenset({429, 500, 502, 503, 504})
    if isinstance(exc, LlmError):
        return bool(exc.retryable or exc.status_code in codes)
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in codes
    return False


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
            delay = min(policy.base_delay_seconds * (2 ** (attempt - 1)), policy.max_delay_seconds)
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


async def complete_with_truncation_retry(
    client: Any,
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
