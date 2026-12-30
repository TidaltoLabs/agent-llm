"""演进任务硬预算熔断原语（EvolveBudgetGuard / BudgetSnapshot / BudgetExceededError）。"""

from __future__ import annotations

import inspect
import math
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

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
) -> tuple[int, float, int, int, int, int, int]:
    """从 TokenUsage、整数 Token 或字典中解析单次累加增量。

    返回值顺序为：
    `(delta_tokens, delta_usd, delta_calls, delta_prompt, delta_completion, delta_cached, delta_reasoning)`。
    """
    delta_tokens = 0
    delta_prompt = 0
    delta_completion = 0
    delta_cached = 0
    delta_reasoning = 0
    mapping_cost: Any = None
    mapping_calls: Any = None

    if usage is None:
        delta_tokens = 0
    elif isinstance(usage, TokenUsage):
        prompt_t = _validate_non_negative_int(usage.prompt_tokens, field_name="usage.prompt_tokens")
        completion_t = _validate_non_negative_int(usage.completion_tokens, field_name="usage.completion_tokens")
        cached_t = _validate_non_negative_int(usage.cached_tokens, field_name="usage.cached_tokens")
        reasoning_t = _validate_non_negative_int(usage.reasoning_tokens, field_name="usage.reasoning_tokens")
        total_t = _validate_non_negative_int(usage.total_tokens, field_name="usage.total_tokens")
        assert (
            prompt_t is not None
            and completion_t is not None
            and cached_t is not None
            and reasoning_t is not None
            and total_t is not None
        )
        # 取 total_tokens 与 prompt + completion 的较大值，防止缺省或偏小的 total_tokens 绕过预算熔断
        delta_tokens = max(total_t, prompt_t + completion_t)
        delta_prompt = prompt_t
        delta_completion = completion_t
        delta_cached = cached_t
        delta_reasoning = reasoning_t
    elif isinstance(usage, int) and not isinstance(usage, bool):
        validated = _validate_non_negative_int(usage, field_name="usage")
        assert validated is not None
        delta_tokens = validated
    elif isinstance(usage, Mapping):
        prompt_t = _validate_non_negative_int(usage.get("prompt_tokens", 0), field_name="usage.prompt_tokens")
        completion_t = _validate_non_negative_int(
            usage.get("completion_tokens", 0),
            field_name="usage.completion_tokens",
        )
        cached_t = _validate_non_negative_int(usage.get("cached_tokens", 0), field_name="usage.cached_tokens")
        reasoning_t = _validate_non_negative_int(
            usage.get("reasoning_tokens", 0),
            field_name="usage.reasoning_tokens",
        )
        assert (
            prompt_t is not None and completion_t is not None and cached_t is not None and reasoning_t is not None
        )
        raw_total = usage.get("total_tokens")
        if raw_total is not None:
            total_t = _validate_non_negative_int(raw_total, field_name="usage.total_tokens")
            assert total_t is not None
            # 取较大值，避免偏小的 total_tokens 绕过预算熔断，同时确保各细项均通过严格校验
            delta_tokens = max(total_t, prompt_t + completion_t)
        else:
            delta_tokens = prompt_t + completion_t
        delta_prompt = prompt_t
        delta_completion = completion_t
        delta_cached = cached_t
        delta_reasoning = reasoning_t
        mapping_cost = usage.get("cost_usd")
        mapping_calls = usage.get("calls")
    else:
        raise TypeError(f"不支持的 usage 类型：{type(usage).__name__}，仅支持 TokenUsage / int / Mapping / None")

    raw_cost = cost_usd if cost_usd is not None else (mapping_cost if mapping_cost is not None else 0.0)
    raw_calls = calls if calls is not None else (mapping_calls if mapping_calls is not None else 1)

    delta_usd = _validate_non_negative_float(raw_cost, field_name="cost_usd")
    delta_calls = _validate_non_negative_int(raw_calls, field_name="calls")
    assert delta_usd is not None and delta_calls is not None
    return (
        delta_tokens,
        delta_usd,
        delta_calls,
        delta_prompt,
        delta_completion,
        delta_cached,
        delta_reasoning,
    )


@dataclass(frozen=True, kw_only=True)
class BudgetSnapshot:
    """演进预算不可变只读快照。"""

    tokens_used: int = 0
    cost_usd: float = 0.0
    calls_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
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


@dataclass(frozen=True, kw_only=True)
class BudgetLedgerState:
    """账本存储返回的不可变累计用量状态。"""

    tokens_used: int = 0
    cost_usd: float = 0.0
    calls_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    exceeded_dimension: BudgetDimension | None = None


@dataclass(frozen=True, kw_only=True)
class BudgetLedgerRecordResult:
    """单次账本记账尝试的结果。"""

    state: BudgetLedgerState
    applied: bool
    deduplicated: bool = False
    exceeded_dimension: BudgetDimension | None = None


@runtime_checkable
class BudgetLedgerStore(Protocol):
    """线程安全同步预算账本窄端口，供线上 Serving 与离线 Evolve 共享同一账本。"""

    def get_state(self) -> BudgetLedgerState:
        """返回当前账本累计状态快照。"""
        ...

    def try_record(
        self,
        delta_tokens: int,
        delta_usd: float,
        delta_calls: int,
        delta_prompt: int,
        delta_completion: int,
        delta_cached: int,
        delta_reasoning: int,
        *,
        charge_id: str | None = None,
        max_tokens: int | None = None,
        max_usd: float | None = None,
        max_calls: int | None = None,
        record_on_exceed: bool = False,
    ) -> BudgetLedgerRecordResult:
        """原子检查限额、执行幂等去重并尝试记账。

        当 `record_on_exceed=True` 时，即使本次增量使累计值超出上限，也仍记录真实消耗
        （不污染其他不同阈值守卫的熔断锁存），并返回按本次限额判定的 `exceeded_dimension`。
        """
        ...

    def reset(self) -> None:
        """清空账本累计用量、熔断标记与去重记录。"""
        ...


def _detect_dimension_exceeded(
    tokens_used: int,
    cost_usd: float,
    calls_used: int,
    *,
    max_tokens: int | None,
    max_usd: float | None,
    max_calls: int | None,
    inclusive: bool = False,
) -> BudgetDimension | None:
    """按固定顺序（tokens -> usd -> calls）判定是否超限；inclusive=True 时达上限即拦。"""
    if max_tokens is not None and (tokens_used >= max_tokens if inclusive else tokens_used > max_tokens):
        return "tokens"
    if max_usd is not None and (cost_usd >= max_usd if inclusive else cost_usd > max_usd):
        return "usd"
    if max_calls is not None and (calls_used >= max_calls if inclusive else calls_used > max_calls):
        return "calls"
    return None


class InMemoryBudgetLedgerStore:
    """默认有界内存预算账本：内部 `threading.Lock` 原子检查/扣费 + `OrderedDict` LRU 有界去重。

    注意：`seen_charge_ids` 容量受 `max_seen_charge_ids` 限制；当超出容量按 LRU 淘汰最旧记录后，
    再次重放已被淘汰的 `charge_id` 会被视为新请求并重新计费。
    """

    def __init__(self, *, max_seen_charge_ids: int = 10_000) -> None:
        """初始化内存账本；`max_seen_charge_ids` 必须为正整数。"""
        if (
            isinstance(max_seen_charge_ids, bool)
            or not isinstance(max_seen_charge_ids, int)
            or max_seen_charge_ids <= 0
        ):
            raise ValueError(f"max_seen_charge_ids 必须为正整数，实际：{max_seen_charge_ids!r}")
        self._max_seen_charge_ids = max_seen_charge_ids
        self._lock = threading.Lock()
        self._tokens_used = 0
        self._cost_usd = 0.0
        self._calls_used = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._cached_tokens = 0
        self._reasoning_tokens = 0
        self._seen_charge_ids: OrderedDict[str, None] = OrderedDict()

    def _state_unlocked(self) -> BudgetLedgerState:
        return BudgetLedgerState(
            tokens_used=self._tokens_used,
            cost_usd=self._cost_usd,
            calls_used=self._calls_used,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            cached_tokens=self._cached_tokens,
            reasoning_tokens=self._reasoning_tokens,
            exceeded_dimension=None,
        )

    def _record_charge_id_unlocked(self, charge_id: str) -> None:
        self._seen_charge_ids[charge_id] = None
        self._seen_charge_ids.move_to_end(charge_id)
        while len(self._seen_charge_ids) > self._max_seen_charge_ids:
            self._seen_charge_ids.popitem(last=False)

    def get_state(self) -> BudgetLedgerState:
        """线程安全返回当前不可变账本状态。"""
        with self._lock:
            return self._state_unlocked()

    def try_record(
        self,
        delta_tokens: int,
        delta_usd: float,
        delta_calls: int,
        delta_prompt: int,
        delta_completion: int,
        delta_cached: int,
        delta_reasoning: int,
        *,
        charge_id: str | None = None,
        max_tokens: int | None = None,
        max_usd: float | None = None,
        max_calls: int | None = None,
        record_on_exceed: bool = False,
    ) -> BudgetLedgerRecordResult:
        """原子检查限额并记账。

        说明：
        - 默认 `record_on_exceed=False`（符合窄端口预检扣费契约）：若拟累加后会超出任一维度上限，
          则拒绝扣费且不登记 `charge_id`；
        - 当 `record_on_exceed=True`（供 `EvolveBudgetGuard` 后付费实耗入账兼容既有 1.x 语义）：
          仍累加本次真实消耗、登记 `charge_id`，并仅返回按本次限额判定的 `exceeded_dimension`
          （不在账本层全局锁存，避免紧阈值守卫毒化共享同一账本的宽阈值守卫）；
        - `charge_id` 去重表有界（LRU 淘汰），超过 `max_seen_charge_ids` 被淘汰的旧 ID 重放时会重新计费。
        """
        with self._lock:
            if charge_id is not None and charge_id in self._seen_charge_ids:
                self._seen_charge_ids.move_to_end(charge_id)
                cur = self._state_unlocked()
                cur_dim = _detect_dimension_exceeded(
                    cur.tokens_used,
                    cur.cost_usd,
                    cur.calls_used,
                    max_tokens=max_tokens,
                    max_usd=max_usd,
                    max_calls=max_calls,
                )
                return BudgetLedgerRecordResult(
                    state=cur,
                    applied=False,
                    deduplicated=True,
                    exceeded_dimension=cur_dim,
                )

            next_tokens = self._tokens_used + delta_tokens
            next_usd = self._cost_usd + delta_usd
            next_calls = self._calls_used + delta_calls
            dim = _detect_dimension_exceeded(
                next_tokens,
                next_usd,
                next_calls,
                max_tokens=max_tokens,
                max_usd=max_usd,
                max_calls=max_calls,
            )

            if not record_on_exceed and dim is not None:
                cur = self._state_unlocked()
                return BudgetLedgerRecordResult(
                    state=cur,
                    applied=False,
                    deduplicated=False,
                    exceeded_dimension=dim,
                )

            self._tokens_used = next_tokens
            self._cost_usd = next_usd
            self._calls_used = next_calls
            self._prompt_tokens += delta_prompt
            self._completion_tokens += delta_completion
            self._cached_tokens += delta_cached
            self._reasoning_tokens += delta_reasoning
            if charge_id is not None:
                self._record_charge_id_unlocked(charge_id)
            new_state = self._state_unlocked()
            return BudgetLedgerRecordResult(
                state=new_state,
                applied=True,
                deduplicated=False,
                exceeded_dimension=dim,
            )

    def reset(self) -> None:
        """线程安全地清空累计用量与去重队列。"""
        with self._lock:
            self._tokens_used = 0
            self._cost_usd = 0.0
            self._calls_used = 0
            self._prompt_tokens = 0
            self._completion_tokens = 0
            self._cached_tokens = 0
            self._reasoning_tokens = 0
            self._seen_charge_ids.clear()


def _supports_record_on_exceed_kwarg(store: BudgetLedgerStore) -> bool:
    """探测账本 `try_record` 是否接受 `record_on_exceed` 关键字参数（兼容旧 1.x 自定义实现）。"""
    try:
        sig = inspect.signature(store.try_record)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "record_on_exceed" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


class EvolveBudgetGuard:
    """线程/协程安全的演进预算硬上限守卫（Tokens / USD / 调用次数）。

    说明：
    - 任一上限设为 `None` 表示该维度不限；设为 `0` / `0.0` 表示任何正增量都会立即熔断。
    - 默认委托内部有界 `InMemoryBudgetLedgerStore`；也可通过 `ledger_store` 注入共享账本，
      使线上 Serving 与离线 Evolve 共享同一累计额度与 `charge_id` 幂等去重。
    - 熔断锁存按守卫实例维度隔离：异构限额（如紧阈值与宽阈值）共享同一账本时，
      紧阈值守卫的超限锁存不会误拦仍未达上限的宽阈值守卫。
    - `record(..., charge_id=...)` 原子累加、幂等去重并判定阈值，触发熔断后锁存首个超限维度，
      后续调用持续抛出 `BudgetExceededError`。
    - `assert_within_budget()` 提供只读预检：任一上限维度已达或超过上限时直接抛出 `BudgetExceededError`，
      不递增计数且不锁存熔断状态。
    """

    def __init__(
        self,
        *,
        max_tokens: int | None = None,
        max_usd: float | None = None,
        max_calls: int | None = None,
        ledger_store: BudgetLedgerStore | None = None,
    ) -> None:
        """初始化演进预算守卫并校验各维度上限。"""
        self._max_tokens = _validate_non_negative_int(max_tokens, field_name="max_tokens", allow_none=True)
        self._max_usd = _validate_non_negative_float(max_usd, field_name="max_usd", allow_none=True)
        self._max_calls = _validate_non_negative_int(max_calls, field_name="max_calls", allow_none=True)
        if ledger_store is not None and not isinstance(ledger_store, BudgetLedgerStore):
            raise TypeError(f"ledger_store 必须实现 BudgetLedgerStore 协议，实际：{type(ledger_store).__name__}")
        self._ledger_store: BudgetLedgerStore = (
            ledger_store if ledger_store is not None else InMemoryBudgetLedgerStore()
        )
        self._supports_record_on_exceed = _supports_record_on_exceed_kwarg(self._ledger_store)
        self._lock = threading.Lock()
        self._latched_dimension: BudgetDimension | None = None

    @property
    def ledger_store(self) -> BudgetLedgerStore:
        """返回当前守卫绑定的预算账本实例。"""
        return self._ledger_store

    def _to_snapshot(
        self,
        state: BudgetLedgerState,
        *,
        exceeded_override: BudgetDimension | None = None,
        latched_dim: BudgetDimension | None = None,
    ) -> BudgetSnapshot:
        """将账本状态转换为携带当前守卫上限配置的不可变预算快照。"""
        eff_dim = latched_dim if latched_dim is not None else exceeded_override
        return BudgetSnapshot(
            tokens_used=state.tokens_used,
            cost_usd=state.cost_usd,
            calls_used=state.calls_used,
            prompt_tokens=state.prompt_tokens,
            completion_tokens=state.completion_tokens,
            cached_tokens=state.cached_tokens,
            reasoning_tokens=state.reasoning_tokens,
            max_tokens=self._max_tokens,
            max_usd=self._max_usd,
            max_calls=self._max_calls,
            exceeded_dimension=eff_dim,
        )

    def assert_within_budget(self) -> BudgetSnapshot:
        """只读预检当前预算是否仍可用；已熔断或任一维度达上限时直接抛出 `BudgetExceededError`。

        注意：预检不会修改任何累计计数，也不会锁存 `exceeded_dimension`。
        """
        state = self._ledger_store.get_state()
        with self._lock:
            latched = self._latched_dimension
        dim = latched
        if dim is None:
            dim = _detect_dimension_exceeded(
                state.tokens_used,
                state.cost_usd,
                state.calls_used,
                max_tokens=self._max_tokens,
                max_usd=self._max_usd,
                max_calls=self._max_calls,
                inclusive=True,
            )
        if dim is not None:
            raise BudgetExceededError(self._to_snapshot(state, exceeded_override=dim, latched_dim=latched))
        return self._to_snapshot(state, latched_dim=latched)

    def record(
        self,
        usage: TokenUsage | int | Mapping[str, Any] | None = None,
        *,
        cost_usd: float | None = None,
        calls: int | None = None,
        charge_id: str | None = None,
    ) -> BudgetSnapshot:
        """原子累加单次调用用量；支持 `charge_id` 幂等防双计，超限时立即抛出 `BudgetExceededError`。"""
        cid: str | None = None
        if charge_id is not None:
            if not isinstance(charge_id, str):
                raise TypeError(f"charge_id 必须为 str 或 None，实际：{type(charge_id).__name__}")
            stripped = charge_id.strip()
            if stripped:
                cid = stripped

        (
            delta_tokens,
            delta_usd,
            delta_calls,
            delta_prompt,
            delta_completion,
            delta_cached,
            delta_reasoning,
        ) = _extract_usage_deltas(
            usage,
            cost_usd=cost_usd,
            calls=calls,
        )
        if not self._supports_record_on_exceed:
            with self._lock:
                latched_before = self._latched_dimension
            if latched_before is not None:
                state_now = self._ledger_store.get_state()
                raise BudgetExceededError(self._to_snapshot(state_now, latched_dim=latched_before))
        if self._supports_record_on_exceed:
            result = self._ledger_store.try_record(
                delta_tokens,
                delta_usd,
                delta_calls,
                delta_prompt,
                delta_completion,
                delta_cached,
                delta_reasoning,
                charge_id=cid,
                max_tokens=self._max_tokens,
                max_usd=self._max_usd,
                max_calls=self._max_calls,
                record_on_exceed=True,
            )
        else:
            result = self._ledger_store.try_record(
                delta_tokens,
                delta_usd,
                delta_calls,
                delta_prompt,
                delta_completion,
                delta_cached,
                delta_reasoning,
                charge_id=cid,
                max_tokens=self._max_tokens,
                max_usd=self._max_usd,
                max_calls=self._max_calls,
            )

        state = result.state
        detected = _detect_dimension_exceeded(
            state.tokens_used,
            state.cost_usd,
            state.calls_used,
            max_tokens=self._max_tokens,
            max_usd=self._max_usd,
            max_calls=self._max_calls,
        )
        rejected_new = not result.applied and not result.deduplicated
        candidate_dim = result.exceeded_dimension if result.exceeded_dimension is not None else detected
        if rejected_new and candidate_dim is None:
            candidate_dim = _detect_dimension_exceeded(
                state.tokens_used + delta_tokens,
                state.cost_usd + delta_usd,
                state.calls_used + delta_calls,
                max_tokens=self._max_tokens,
                max_usd=self._max_usd,
                max_calls=self._max_calls,
            )
        with self._lock:
            if self._latched_dimension is None and candidate_dim is not None:
                self._latched_dimension = candidate_dim
            latched = self._latched_dimension
        snap = self._to_snapshot(state, exceeded_override=candidate_dim, latched_dim=latched)
        if snap.is_exceeded or rejected_new:
            raise BudgetExceededError(snap)
        return snap

    def snapshot(self) -> BudgetSnapshot:
        """线程安全地返回当前不可变预算快照。"""
        state = self._ledger_store.get_state()
        with self._lock:
            latched = self._latched_dimension
        dim = latched
        if dim is None:
            dim = _detect_dimension_exceeded(
                state.tokens_used,
                state.cost_usd,
                state.calls_used,
                max_tokens=self._max_tokens,
                max_usd=self._max_usd,
                max_calls=self._max_calls,
                inclusive=False,
            )
        return self._to_snapshot(state, exceeded_override=dim, latched_dim=latched)
