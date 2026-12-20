"""声明式判断型单步调用契约（JudgmentSpec + run_judgment）：填补纯分类器与 ReAct 主循环之间的空白。"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, runtime_checkable

from tidaltolabs.agent_llm.retry import (
    RetryPolicy,
    compute_backoff_delay,
    is_retryable_error,
    is_truncated,
    run_with_transient_retry,
)
from tidaltolabs.agent_llm.router import DEFAULT_CHAT_SLOT, LlmRouter, RoutedChatClient
from tidaltolabs.agent_llm.streaming import is_malformed_tool_args
from tidaltolabs.agent_llm.types import ChatOptions, ChatResponse, LlmMessage, ToolCall

logger = logging.getLogger(__name__)

FailurePolicy = Literal["fail_open", "fail_closed"]


@runtime_checkable
class SupportsJudgmentRouter(Protocol):
    """判断型单步调用最小路由鸭子类型协议（兼容 `LlmRouter` 与宿主自定义桥接）。"""

    def chat(self, slot: str = DEFAULT_CHAT_SLOT) -> Any: ...


def _client_accepts_disable_retry(client: Any) -> bool:
    """探测底层 ChatClient.complete 是否支持 `disable_retry` 形参（含 `RoutedChatClient`）。"""
    if isinstance(client, RoutedChatClient):
        return True
    complete_fn = getattr(client, "complete", None)
    if not callable(complete_fn):
        return False
    try:
        sig = inspect.signature(complete_fn)
    except (TypeError, ValueError):
        return False
    return "disable_retry" in sig.parameters


@dataclass(frozen=True)
class Verdict:
    """语义校验返回裁决：`feedback` 在 `ok=False` 时会直接传入下一次尝试的 `make_input`。"""

    ok: bool
    feedback: Any = None


@dataclass(frozen=True)
class JudgmentInput:
    """单步判断型调用输入（任务说明、具名只读材料与显式执行指令）。"""

    instruction: str
    materials: Sequence[tuple[str, str | None]] = ()
    directive: str = ""


@dataclass(frozen=True, kw_only=True)
class JudgmentSpec:
    """判断型单步 LLM 调用的强制声明契约（无默认 `failure_policy` 与无默认 `max_tokens`）。"""

    name: str
    output: Literal["tool", "text"]
    max_attempts: int
    failure_policy: FailurePolicy
    max_tokens: int
    output_tool: Sequence[dict[str, Any]] | Callable[[], Sequence[dict[str, Any]]] | None = None
    fallback: Callable[[], Any] | None = None
    validate: Callable[[Any], Verdict] | None = None
    retry_policy: RetryPolicy | None = None
    tolerate_name_drift: bool = True
    tool_choice: Any = None
    enable_thinking: bool = False
    temperature: float = 0.0
    chat_options_overrides: Mapping[str, Any] | None = None
    default_directive: str | None = None
    malformed_args_feedback: str | None = None

    def __post_init__(self) -> None:
        if self.failure_policy == "fail_closed" and self.fallback is not None:
            raise ValueError(
                f"判断型能力 {self.name!r} 声明为 fail_closed，严禁设置 fallback——失败必须保持拦截态"
            )
        if self.failure_policy not in ("fail_open", "fail_closed"):
            raise ValueError(f"判断型能力 {self.name!r} 的 failure_policy 非法：{self.failure_policy!r}")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError(f"判断型能力 {self.name!r} 的 max_attempts 必须为正整数：{self.max_attempts!r}")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError(f"判断型能力 {self.name!r} 的 max_tokens 必须为正整数：{self.max_tokens!r}")
        if self.output not in ("tool", "text"):
            raise ValueError(f"判断型能力 {self.name!r} 的 output 非法：{self.output!r}")
        if self.chat_options_overrides is not None:
            object.__setattr__(self, "chat_options_overrides", dict(self.chat_options_overrides))


@dataclass
class JudgmentResult:
    """`run_judgment()` 结构化执行结果；正常业务异常不外抛，均体现于 `outcome` 与 `error`。"""

    outcome: Literal["ok", "fallback", "failed"]
    value: Any = None
    attempts: int = 0
    error: Literal["exception", "no_output", "rejected", "truncated"] | None = None
    exception: BaseException | None = None
    raw: ChatResponse | None = None
    tool_call: ToolCall | None = None
    rejected: Any = None


def build_judgment_messages(
    instruction: str,
    materials: Sequence[tuple[str, str | None]],
    directive: str,
    *,
    default_directive: str | None = None,
) -> list[LlmMessage]:
    """判断型调用唯一消息构造原语：恒产 2 条消息（system=说明+具名材料，user=指令），避免对话历史诱发接话。"""
    sections = [instruction.strip()]
    for name, content in materials:
        text = (content or "").strip()
        if text:
            sections.append(f"## {name}\n{text}")
    fallback_dir = (default_directive or "").strip() or "Please output the required judgment result directly."
    return [
        LlmMessage.text("system", "\n\n".join(sections)),
        LlmMessage.text("user", directive.strip() or fallback_dir),
    ]


def pick_forced_tool_call(
    response: ChatResponse,
    expected_name: str,
    *,
    tolerate_name_drift: bool = True,
) -> ToolCall | None:
    """从单工具强制调用响应中提取工具调用，可在单返回且开启容错时兼容开源模型参数名漂移。"""
    calls = response.tool_calls
    if not calls:
        return None
    exact = next((c for c in calls if c.name == expected_name), None)
    if exact is not None:
        return exact
    if tolerate_name_drift and len(calls) == 1:
        return calls[0]
    return None


async def _maybe_await(res: Awaitable[None] | None) -> None:
    if inspect.isawaitable(res):
        await res


async def run_judgment(
    spec: JudgmentSpec,
    make_input: Callable[[int, Any], JudgmentInput],
    *,
    router: SupportsJudgmentRouter | LlmRouter,
    slot: str | None = None,
    model_id: str | None = None,
    on_attempt: Callable[[str, int], Awaitable[None] | None] | None = None,
    on_complete: Callable[[str, JudgmentResult], Awaitable[None] | None] | None = None,
    sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
) -> JudgmentResult:
    """按声明契约执行判断型单步调用：构造两条消息 -> 有界重试 -> 输出校验 -> 明确兜底或拒绝。"""
    if spec.output == "tool" and spec.output_tool is None:
        raise ValueError(f"判断型能力 {spec.name!r} 为 tool 输出但未声明 output_tool")

    if spec.chat_options_overrides:
        allowed_override_keys = {
            "top_p",
            "top_k",
            "presence_penalty",
            "reasoning_effort",
            "preserve_thinking",
            "stop",
            "response_format",
            "thinking_budget_tokens",
            "clear_thinking",
            "unsupported_param_policy",
            "extra_params",
        }
        unknown_keys = sorted(set(spec.chat_options_overrides.keys()) - allowed_override_keys)
        if unknown_keys:
            raise ValueError(
                f"JudgmentSpec({spec.name!r}).chat_options_overrides 包含不支持的字段: {unknown_keys}"
            )

    # 在进入重试循环前预先校验工具声明，避免把配置错误吞成业务失败
    tools_schema: list[dict[str, Any]] = []
    expected_name = ""
    if spec.output == "tool":
        tools_schema = list(spec.output_tool() if callable(spec.output_tool) else (spec.output_tool or ()))
        if not tools_schema:
            raise ValueError(f"判断型能力 {spec.name!r} 的 output_tool 解析为空")
        first_tool = tools_schema[0]
        fn_meta = first_tool.get("function") if isinstance(first_tool, dict) else None
        if isinstance(fn_meta, dict) and fn_meta.get("name"):
            expected_name = str(fn_meta["name"])
        elif isinstance(first_tool, dict) and first_tool.get("name"):
            expected_name = str(first_tool["name"])
        if not expected_name:
            raise ValueError(f"判断型能力 {spec.name!r} 的 output_tool 缺少工具名称")

    target = model_id if model_id is not None else (slot or DEFAULT_CHAT_SLOT)
    is_slot = model_id is None
    if model_id is not None:
        by_model = getattr(router, "chat_by_model", None)
        client = by_model(model_id) if callable(by_model) else router.chat(target)
    else:
        client = router.chat(target)
    resolve_cap = getattr(router, "resolve_capability", None)
    cap = resolve_cap(target, is_slot=is_slot) if callable(resolve_cap) else None

    raw_max_out = getattr(cap, "max_output_tokens", None) if cap is not None else None
    cap_output = raw_max_out if isinstance(raw_max_out, int) and raw_max_out > 0 else 32_768
    max_tokens_cap = max(spec.max_tokens, min(32_768, cap_output))
    cur_max_tokens = spec.max_tokens

    result = JudgmentResult(outcome="failed")
    rejected: Any = None
    attempts_done = 0

    for attempt in range(1, spec.max_attempts + 1):
        attempts_done = attempt
        if on_attempt is not None:
            await _maybe_await(on_attempt(spec.name, attempt))

        try:
            j_input = make_input(attempt, rejected)
            messages = build_judgment_messages(
                j_input.instruction,
                j_input.materials,
                j_input.directive,
                default_directive=spec.default_directive,
            )
            eff_tool_choice = spec.tool_choice
            if spec.output == "tool" and eff_tool_choice is None and len(tools_schema) == 1:
                eff_tool_choice = {"type": "function", "function": {"name": expected_name}}
            options = ChatOptions(
                enable_thinking=spec.enable_thinking,
                temperature=spec.temperature,
                max_tokens=cur_max_tokens,
                tool_choice=eff_tool_choice if spec.output == "tool" else None,
            )
            if spec.chat_options_overrides:
                allowed = dict(spec.chat_options_overrides)
                if allowed:
                    options = replace(options, **allowed)

            # 始终跳过客户端内层瞬时重试，由 run_judgment 单层掌控重试预算，彻底杜绝乘法放大
            supports_disable_retry = _client_accepts_disable_retry(client)

            async def _invoke(
                _msgs: list[LlmMessage] = messages,
                _tools: list[dict[str, Any]] = tools_schema,
                _opts: ChatOptions = options,
                _disable: bool = supports_disable_retry,
            ) -> ChatResponse:
                if _disable:
                    return await client.complete(_msgs, tools=_tools, options=_opts, disable_retry=True)
                return await client.complete(_msgs, tools=_tools, options=_opts)

            if spec.retry_policy is not None:
                resp = await run_with_transient_retry(_invoke, policy=spec.retry_policy, sleep_fn=sleep_fn)
            else:
                resp = await _invoke()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            result.raw = None
            result.error = "exception"
            result.exception = exc
            result.tool_call = None
            result.rejected = None
            rejected = None
            logger.warning(
                "[agent_llm.judgment] %s 第 %d/%d 次调用异常：%s",
                spec.name,
                attempt,
                spec.max_attempts,
                exc,
                exc_info=True,
            )
            # 若已声明 spec.retry_policy，说明瞬时传输重试预算已在内层耗尽，不再被外层 attempt 再次乘法放大
            if spec.retry_policy is not None:
                break
            raw_policy = getattr(router, "retry_policy", None)
            eff_policy = (
                raw_policy
                if isinstance(raw_policy, RetryPolicy) and raw_policy.max_attempts > 1
                else RetryPolicy(max_attempts=spec.max_attempts)
            )
            if not is_retryable_error(exc, policy=eff_policy):
                break
            if attempt < spec.max_attempts:
                delay = compute_backoff_delay(attempt, eff_policy, exc=exc)
                if delay > 0:
                    await (sleep_fn or asyncio.sleep)(delay)
            continue

        result.raw = resp
        result.exception = None

        if is_truncated(resp, max_tokens=cur_max_tokens):
            result.error = "truncated"
            result.tool_call = None
            result.rejected = None
            rejected = None
            logger.warning(
                "[agent_llm.judgment] %s 第 %d/%d 次输出触及 max_tokens=%d 截断",
                spec.name,
                attempt,
                spec.max_attempts,
                cur_max_tokens,
            )
            # 截断后对下一轮自动倍增输出预算，上限受模型能力与硬上限约束
            cur_max_tokens = min(max_tokens_cap, cur_max_tokens * 2)
            continue

        value: Any
        if spec.output == "text":
            text_val = resp.content or ""
            if not text_val and bool(getattr(cap, "reasoning_fallback_into_content", False)) and resp.thinking:
                text_val = resp.thinking
            if not text_val.strip():
                result.error = "no_output"
                result.tool_call = None
                result.rejected = None
                rejected = None
                logger.warning(
                    "[agent_llm.judgment] %s 第 %d/%d 次未返回有效文本输出",
                    spec.name,
                    attempt,
                    spec.max_attempts,
                )
                continue
            value = text_val
            result.tool_call = None
        else:
            call = pick_forced_tool_call(
                resp,
                expected_name,
                tolerate_name_drift=spec.tolerate_name_drift,
            )
            if call is None:
                result.error = "no_output"
                result.tool_call = None
                result.rejected = None
                rejected = None
                logger.warning(
                    "[agent_llm.judgment] %s 第 %d/%d 次未命中预期工具 %s（实际 tool_calls=%s）",
                    spec.name,
                    attempt,
                    spec.max_attempts,
                    expected_name,
                    [c.name for c in resp.tool_calls] or "无",
                )
                continue
            if is_malformed_tool_args(call.arguments):
                result.error = "rejected"
                result.tool_call = None
                rejected = (
                    spec.malformed_args_feedback
                    or "Tool arguments failed JSON parsing; please call the tool again with a valid JSON object."
                )
                result.rejected = rejected
                logger.warning(
                    "[agent_llm.judgment] %s 第 %d/%d 次工具参数解析失败（保留 _raw），已拒绝采信",
                    spec.name,
                    attempt,
                    spec.max_attempts,
                )
                continue
            value = dict(call.arguments)
            result.tool_call = call

        if spec.validate is not None:
            try:
                verdict = spec.validate(value)
            except asyncio.CancelledError:
                raise
            except (TypeError, KeyError, AttributeError) as exc:
                result.error = "exception"
                result.exception = exc
                result.tool_call = None
                result.rejected = None
                rejected = None
                logger.error(
                    "[agent_llm.judgment] %s 第 %d/%d 次校验器触发确定性代码异常（不再重试）：%s",
                    spec.name,
                    attempt,
                    spec.max_attempts,
                    exc,
                    exc_info=True,
                )
                break
            except Exception as exc:
                result.error = "exception"
                result.exception = exc
                result.tool_call = None
                result.rejected = None
                rejected = None
                logger.warning(
                    "[agent_llm.judgment] %s 第 %d/%d 次校验器抛出异常：%s",
                    spec.name,
                    attempt,
                    spec.max_attempts,
                    exc,
                    exc_info=True,
                )
                continue
            if not verdict.ok:
                result.error = "rejected"
                rejected = verdict.feedback
                result.rejected = verdict.feedback
                logger.warning(
                    "[agent_llm.judgment] %s 第 %d/%d 次输出被校验器拒绝：%r",
                    spec.name,
                    attempt,
                    spec.max_attempts,
                    verdict.feedback,
                )
                continue

        result.outcome = "ok"
        result.value = value
        result.attempts = attempts_done
        result.error = None
        result.rejected = None
        if on_complete is not None:
            await _maybe_await(on_complete(spec.name, result))
        return result

    result.attempts = attempts_done
    if spec.failure_policy == "fail_open":
        result.outcome = "fallback"
        result.value = spec.fallback() if spec.fallback is not None else None
    else:
        result.outcome = "failed"
        result.value = None

    if on_complete is not None:
        await _maybe_await(on_complete(spec.name, result))
    return result
