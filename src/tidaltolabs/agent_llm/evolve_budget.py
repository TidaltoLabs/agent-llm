"""演进任务硬预算熔断原语（EvolveBudgetGuard / BudgetSnapshot / BudgetExceededError）。"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.types import TokenUsage

BudgetDimension = Literal["tokens", "usd", "calls"]


def _validate_non_negative_int(value: Any, *, field_name: str, allow_none: bool = False) -> int | None:
    """校验非负整数参数（显式拒绝 bool 与负数）。"""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} 必须为非负整数，不能为 None")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} 必须为非负整数，实际：{value!r}")
    return value


def _validate_non_negative_float(value: Any, *, field_name: str, allow_none: bool = False) -> float | None:
    """校验有限非负浮点参数（显式拒绝 bool、NaN、Inf 与负数）。"""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} 必须为有限非负数，不能为 None")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} 必须为有限非负数，实际：{value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{field_name} 必须为有限非负数，实际：{value!r}")
    return fval


def _extract_usage_deltas(
    usage: TokenUsage | int | Mapping[str, Any] | None,
    *,
    cost_usd: float | None,
    calls: int | None,
) -> tuple[int, float, int]:
    """从 TokenUsage、整数 Token 或字典中解析单次累加增量（tokens, usd, calls）。"""
    delta_tokens = 0
    mapping_cost: Any = None
    mapping_calls: Any = None

    if usage is None:
        delta_tokens = 0
    elif isinstance(usage, TokenUsage):
        prompt_t = _validate_non_negative_int(usage.prompt_tokens, field_name="usage.prompt_tokens")
        completion_t = _validate_non_negative_int(usage.completion_tokens, field_name="usage.completion_tokens")
        total_t = _validate_non_negative_int(usage.total_tokens, field_name="usage.total_tokens")
        assert prompt_t is not None and completion_t is not None and total_t is not None
        # 当调用方未显式填写 total_tokens（保持默认值 0）时，自动回落为 prompt + completion
        delta_tokens = total_t if total_t > 0 else (prompt_t + completion_t)
    elif isinstance(usage, int) and not isinstance(usage, bool):
        validated = _validate_non_negative_int(usage, field_name="usage")
        assert validated is not None
        delta_tokens = validated
    elif isinstance(usage, Mapping):
        raw_total = usage.get("total_tokens")
        if raw_total is not None:
            total_t = _validate_non_negative_int(raw_total, field_name="usage.total_tokens")
            assert total_t is not None
            if total_t > 0:
                delta_tokens = total_t
            else:
                prompt_t = _validate_non_negative_int(usage.get("prompt_tokens", 0), field_name="usage.prompt_tokens")
                completion_t = _validate_non_negative_int(
                    usage.get("completion_tokens", 0),
                    field_name="usage.completion_tokens",
                )
                assert prompt_t is not None and completion_t is not None
                delta_tokens = prompt_t + completion_t
        else:
            prompt_t = _validate_non_negative_int(usage.get("prompt_tokens", 0), field_name="usage.prompt_tokens")
            completion_t = _validate_non_negative_int(
                usage.get("completion_tokens", 0),
                field_name="usage.completion_tokens",
            )
            assert prompt_t is not None and completion_t is not None
            delta_tokens = prompt_t + completion_t
        mapping_cost = usage.get("cost_usd")
        mapping_calls = usage.get("calls")
    else:
        raise TypeError(f"不支持的 usage 类型：{type(usage).__name__}，仅支持 TokenUsage / int / Mapping / None")

    raw_cost = cost_usd if cost_usd is not None else (mapping_cost if mapping_cost is not None else 0.0)
    raw_calls = calls if calls is not None else (mapping_calls if mapping_calls is not None else 1)

    delta_usd = _validate_non_negative_float(raw_cost, field_name="cost_usd")
    delta_calls = _validate_non_negative_int(raw_calls, field_name="calls")
    assert delta_usd is not None and delta_calls is not None
    return delta_tokens, delta_usd, delta_calls


@dataclass(frozen=True, kw_only=True)
class BudgetSnapshot:
    """演进预算不可变只读快照。"""

    tokens_used: int = 0
    cost_usd: float = 0.0
    calls_used: int = 0
    max_tokens: int | None = None
    max_usd: float | None = None
    max_calls: int | None = None
    exceeded_dimension: BudgetDimension | None = None

    @property
    def is_exceeded(self) -> bool:
        """返回当前快照是否已触发任一维度预算熔断。"""
        return self.exceeded_dimension is not None


class BudgetExceededError(LlmError):
    """演进预算超限熔断异常，不可重试并携带只读 `BudgetSnapshot`。"""

    def __init__(self, snapshot: BudgetSnapshot, message: str | None = None) -> None:
        """初始化预算熔断异常。"""
        self.snapshot = snapshot
        dim = snapshot.exceeded_dimension or "unknown"
        detail = message or (
            f"演进预算超限（维度={dim}）："
            f"tokens={snapshot.tokens_used}/{snapshot.max_tokens}, "
            f"usd={snapshot.cost_usd:.6f}/{snapshot.max_usd}, "
            f"calls={snapshot.calls_used}/{snapshot.max_calls}"
        )
        # 显式标 retryable=False，确保 RetryPolicy / run_judgment 绝不重试已熔断的演进任务
        super().__init__("BUDGET_EXCEEDED", detail, status_code=429, retryable=False)


class EvolveBudgetGuard:
    """线程/协程安全的演进预算硬上限守卫（Tokens / USD / 调用次数）。

    说明：
    - 任一上限设为 `None` 表示该维度不限；设为 `0` / `0.0` 表示任何正增量都会立即熔断。
    - `record(...)` 使用 `threading.Lock` 保护原子累加与阈值判定，保证多线/协程并发下
      用量单调不减，且一旦触发熔断后锁存首个超限维度，后续调用持续抛出 `BudgetExceededError`。
    """

    def __init__(
        self,
        *,
        max_tokens: int | None = None,
        max_usd: float | None = None,
        max_calls: int | None = None,
    ) -> None:
        """初始化演进预算守卫并校验各维度上限。"""
        self._max_tokens = _validate_non_negative_int(max_tokens, field_name="max_tokens", allow_none=True)
        self._max_usd = _validate_non_negative_float(max_usd, field_name="max_usd", allow_none=True)
        self._max_calls = _validate_non_negative_int(max_calls, field_name="max_calls", allow_none=True)
        self._lock = threading.Lock()
        self._tokens_used = 0
        self._cost_usd = 0.0
        self._calls_used = 0
        self._exceeded_dimension: BudgetDimension | None = None

    def _build_snapshot_unlocked(self) -> BudgetSnapshot:
        """在持锁状态下构建当前不可变预算快照。"""
        return BudgetSnapshot(
            tokens_used=self._tokens_used,
            cost_usd=self._cost_usd,
            calls_used=self._calls_used,
            max_tokens=self._max_tokens,
            max_usd=self._max_usd,
            max_calls=self._max_calls,
            exceeded_dimension=self._exceeded_dimension,
        )

    def _detect_exceeded_unlocked(self) -> BudgetDimension | None:
        """按固定顺序（tokens -> usd -> calls）检测是否已超过任一硬上限。"""
        if self._max_tokens is not None and self._tokens_used > self._max_tokens:
            return "tokens"
        if self._max_usd is not None and self._cost_usd > self._max_usd:
            return "usd"
        if self._max_calls is not None and self._calls_used > self._max_calls:
            return "calls"
        return None

    def record(
        self,
        usage: TokenUsage | int | Mapping[str, Any] | None = None,
        *,
        cost_usd: float | None = None,
        calls: int | None = None,
    ) -> BudgetSnapshot:
        """原子累加单次调用用量；若已熔断或累加后任一维度超限，立即抛出 `BudgetExceededError`。"""
        delta_tokens, delta_usd, delta_calls = _extract_usage_deltas(
            usage,
            cost_usd=cost_usd,
            calls=calls,
        )
        with self._lock:
            self._tokens_used += delta_tokens
            self._cost_usd += delta_usd
            self._calls_used += delta_calls
            if self._exceeded_dimension is None:
                self._exceeded_dimension = self._detect_exceeded_unlocked()
            snap = self._build_snapshot_unlocked()
            if snap.is_exceeded:
                raise BudgetExceededError(snap)
            return snap

    def snapshot(self) -> BudgetSnapshot:
        """线程安全地返回当前不可变预算快照。"""
        with self._lock:
            return self._build_snapshot_unlocked()
