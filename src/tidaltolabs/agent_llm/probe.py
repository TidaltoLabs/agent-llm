"""真实长上下文「头+正中」双口令窗口探针：用于实测网关与模型真实可用的有效上下文深度。"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from tidaltolabs.agent_llm.retry import is_retryable_error
from tidaltolabs.agent_llm.router import DEFAULT_CHAT_SLOT, LlmRouter
from tidaltolabs.agent_llm.types import ChatOptions, LlmMessage

_FILLER_WORDS = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon "
    "phi chi psi omega river mountain window garden bridge market harbor forest engine paper silver copper"
).split()


@dataclass(frozen=True)
class WindowProbeStep:
    """单个目标窗口档位的双口令实测结果。"""

    target_tokens: int
    prompt_tokens: int | None
    head_ok: bool
    mid_ok: bool
    recalled: bool
    seconds: float
    attempts: int
    error: str | None = None


@dataclass(frozen=True)
class WindowProbeReport:
    """模型真实上下文窗口阶梯探测汇总报告（供校准 `ModelCapabilityRegistry`）。"""

    model: str
    best_recalled_prompt_tokens: int
    probes: tuple[WindowProbeStep, ...]
    total_prompt_tokens: int = 0


def _normalize_locale(locale: str) -> Literal["en", "zh"]:
    """严格校验探针语言标识，仅接受 'en' 或 'zh'。"""
    if locale == "en":
        return "en"
    if locale == "zh":
        return "zh"
    raise ValueError(f"不支持的 locale={locale!r}，仅支持 'en' 或 'zh'")


def build_window_probe_messages(
    target_tokens: int,
    secret_head: str,
    secret_mid: str,
    *,
    rng: random.Random | None = None,
    locale: Literal["en", "zh"] = "en",
) -> list[LlmMessage]:
    """构造在开头与正中间分别嵌入随机口令的长填充提示词（识破网关「留首尾截中间」静默截断）。"""
    eff_locale = _normalize_locale(locale)
    generator = rng or random.Random(f"{secret_head}-{secret_mid}")
    n_words = max(20, int(target_tokens / 1.3))
    words = [generator.choice(_FILLER_WORDS) for _ in range(n_words)]
    mid_idx = len(words) // 2
    filler = " ".join(words[:mid_idx]) + f"\n[MIDDLE_TOKEN: {secret_mid}]\n" + " ".join(words[mid_idx:])
    if eff_locale == "zh":
        prompt = (
            f"请记住两个口令。第一个口令（HEAD_TOKEN）是：{secret_head}。"
            "第二个口令隐藏在下方文本正中间，标记为 [MIDDLE_TOKEN: ...]。\n\n"
            f"{filler}\n\n"
            "以上为填充文本结束。请仅回复这两个口令：先 HEAD_TOKEN，后 MIDDLE_TOKEN，"
            "用英文逗号分隔，不要输出任何其他内容。"
        )
    else:
        prompt = (
            f"Memorize two tokens. The first token (HEAD_TOKEN) is: {secret_head}. "
            "The second token is hidden in the middle of the text below, labeled [MIDDLE_TOKEN: ...].\n\n"
            f"{filler}\n\n"
            "End of filler text. Reply ONLY with the two tokens: HEAD_TOKEN first, then MIDDLE_TOKEN, "
            "separated by a comma, with no other text."
        )
    return [LlmMessage.text("user", prompt)]


async def probe_context_window(
    router: LlmRouter,
    *,
    slot: str | None = None,
    model_id: str | None = None,
    sizes: Sequence[int] = (32_000, 64_000, 128_000, 200_000),
    timeout_seconds: float = 180.0,
    max_tokens: int = 200,
    transient_attempts: int = 2,
    seed: str | None = None,
    refine_binary_search: bool = False,
    max_total_tokens: int | None = None,
    locale: Literal["en", "zh"] = "en",
) -> WindowProbeReport:
    """阶梯式实测模型真实可用上下文窗口，定向直测主模型防降级链串台，关闭思考并支持预算与二分细化。"""
    eff_locale = _normalize_locale(locale)
    if model_id is not None:
        client = router.chat_by_model(model_id)
    else:
        primary_model_id = router.chat(slot or DEFAULT_CHAT_SLOT).model.id
        client = router.chat_by_model(primary_model_id)
    model_name = client.model.model_name
    rng = random.Random(seed or f"{model_name}-{time.time_ns()}")
    steps: list[WindowProbeStep] = []
    best_tokens = 0
    total_prompt_tokens = 0
    max_tries = max(1, int(transient_attempts))

    async def _run_one(size: int) -> WindowProbeStep:
        nonlocal best_tokens, total_prompt_tokens
        head = f"K{rng.randrange(10**6):06d}X"
        mid = f"M{rng.randrange(10**6):06d}Y"
        msgs = build_window_probe_messages(size, head, mid, rng=rng, locale=eff_locale)
        options = ChatOptions(enable_thinking=False, temperature=0.0, max_tokens=max_tokens)

        t0 = time.monotonic()
        used_tokens: int | None = None
        head_ok = False
        mid_ok = False
        recalled = False
        error_msg: str | None = None
        attempts_done = 0

        for attempt in range(1, max_tries + 1):
            attempts_done = attempt
            try:
                resp = await asyncio.wait_for(
                    client.complete(msgs, options=options, disable_retry=True),
                    timeout=max(0.05, float(timeout_seconds)),
                )
                combined = (resp.content or "") + "\n" + (resp.thinking or "")
                used_tokens = resp.usage.prompt_tokens or None
                if used_tokens is not None:
                    total_prompt_tokens += used_tokens
                head_ok = head in combined
                mid_ok = mid in combined
                recalled = head_ok and mid_ok
                error_msg = None
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {str(exc)[:200]}"
                if not (is_retryable_error(exc) or isinstance(exc, asyncio.TimeoutError)):
                    break

        elapsed = round(time.monotonic() - t0, 2)
        if recalled and used_tokens is not None:
            best_tokens = max(best_tokens, used_tokens)

        step = WindowProbeStep(
            target_tokens=size,
            prompt_tokens=used_tokens,
            head_ok=head_ok,
            mid_ok=mid_ok,
            recalled=recalled,
            seconds=elapsed,
            attempts=attempts_done,
            error=error_msg,
        )
        steps.append(step)
        return step

    last_ok_size: int | None = None
    first_fail_size: int | None = None
    for raw_size in sizes:
        size = int(raw_size)
        if max_total_tokens is not None and total_prompt_tokens >= max_total_tokens:
            break
        step = await _run_one(size)
        if step.error is None and step.recalled:
            last_ok_size = size
        else:
            first_fail_size = size
            break

    if refine_binary_search and last_ok_size is not None and first_fail_size is not None:
        low, high = last_ok_size, first_fail_size
        while high - low > 4096:
            if max_total_tokens is not None and total_prompt_tokens >= max_total_tokens:
                break
            mid_size = (low + high) // 2
            step = await _run_one(mid_size)
            if step.error is None and step.recalled:
                low = mid_size
            else:
                high = mid_size

    return WindowProbeReport(
        model=model_name,
        best_recalled_prompt_tokens=best_tokens,
        probes=tuple(steps),
        total_prompt_tokens=total_prompt_tokens,
    )
