"""真实长上下文「头+正中」双口令窗口探针：用于实测网关与模型真实可用的有效上下文深度。"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass

from tidaltolabs.agent_llm.router import LlmRouter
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


def build_window_probe_messages(
    target_tokens: int,
    secret_head: str,
    secret_mid: str,
    *,
    rng: random.Random | None = None,
) -> list[LlmMessage]:
    """构造在开头与正中间分别嵌入随机口令的长填充提示词（识破网关「留首尾截中间」静默截断）。"""
    generator = rng or random.Random(f"{secret_head}-{secret_mid}")
    n_words = max(20, int(target_tokens / 1.3))
    words = [generator.choice(_FILLER_WORDS) for _ in range(n_words)]
    mid_idx = len(words) // 2
    filler = " ".join(words[:mid_idx]) + f"\n【中间口令：{secret_mid}】\n" + " ".join(words[mid_idx:])
    prompt = (
        f"请记住两个口令。第一个口令（开头口令）：{secret_head}。"
        f"第二个口令藏在下面文字的正中间，以「中间口令」标注。\n\n"
        f"{filler}\n\n"
        "填充文字结束。现在请只回复这两个口令：先写开头口令，再写中间口令，用逗号隔开，不要说别的。"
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
) -> WindowProbeReport:
    """阶梯式实测模型真实可用上下文窗口，关闭思考防小预算空输出并用时间戳种子破除缓存。"""
    client = router.chat_by_model(model_id) if model_id is not None else router.chat(slot or "chat.main")
    model_name = client.model.model_name
    rng = random.Random(seed or f"{model_name}-{time.time_ns()}")
    steps: list[WindowProbeStep] = []
    best_tokens = 0
    max_tries = max(1, int(transient_attempts))

    for size in sizes:
        head = f"K{rng.randrange(10**6):06d}X"
        mid = f"M{rng.randrange(10**6):06d}Y"
        msgs = build_window_probe_messages(int(size), head, mid, rng=rng)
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
                    client.complete(msgs, options=options),
                    timeout=max(0.05, float(timeout_seconds)),
                )
                combined = (resp.content or "") + "\n" + (resp.thinking or "")
                used_tokens = resp.usage.prompt_tokens or None
                head_ok = head in combined
                mid_ok = mid in combined
                recalled = head_ok and mid_ok
                error_msg = None
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {str(exc)[:200]}"

        elapsed = round(time.monotonic() - t0, 2)
        if recalled and used_tokens is not None:
            best_tokens = max(best_tokens, used_tokens)

        step = WindowProbeStep(
            target_tokens=int(size),
            prompt_tokens=used_tokens,
            head_ok=head_ok,
            mid_ok=mid_ok,
            recalled=recalled,
            seconds=elapsed,
            attempts=attempts_done,
            error=error_msg,
        )
        steps.append(step)
        if error_msg is not None or not recalled:
            break

    return WindowProbeReport(
        model=model_name,
        best_recalled_prompt_tokens=best_tokens,
        probes=tuple(steps),
    )
