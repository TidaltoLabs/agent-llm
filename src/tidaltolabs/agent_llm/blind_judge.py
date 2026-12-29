"""匿名盲选确定性洗牌与低成本 JudgmentSpec 辅助构造原语。"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from tidaltolabs.agent_llm.judgment import FailurePolicy, JudgmentSpec, Verdict
from tidaltolabs.agent_llm.retry import RetryPolicy


def _index_to_alpha_id(index: int) -> str:
    """将从 0 开始的索引转换为 `A..Z, AA..AZ, BA...` 匿名字母标识。"""
    if index < 0:
        raise ValueError(f"候选索引必须为非负整数，实际：{index!r}")
    chars: list[str] = []
    n = index
    while True:
        n, rem = divmod(n, 26)
        chars.append(chr(ord("A") + rem))
        if n == 0:
            break
        n -= 1
    return "".join(reversed(chars))


def deterministic_shuffle_candidates(
    labels: Sequence[str],
    *,
    seed_key: str,
) -> dict[str, str]:
    """基于 SHA-1 对候选标签执行跨调用稳定的确定性洗牌，返回匿名 ID -> 原标签双射映射。

    说明：
    - 匿名 ID 序列按 `A..Z, AA..AZ, BA...` 依次分配，支持超过 26 个候选的无碰撞命名。
    - 排序键由 `sha1(f"{seed_key}|{label}")` 与原标签组成，既不受 Python 随机种子影响，
      也不受输入列表原始顺序影响（同一集合 + 同一 `seed_key` 恒产完全一致的映射）。
    - 输入标签严禁重复，以保证返回值严格为双射。
    """
    items = list(labels)
    if not items:
        return {}
    if len(set(items)) != len(items):
        raise ValueError("候选标签存在重复项，无法构造匿名双射映射")

    def _sort_key(label: str) -> tuple[bytes, str]:
        digest = hashlib.sha1(f"{seed_key}|{label}".encode(), usedforsecurity=False).digest()
        return (digest, label)

    ordered = sorted(items, key=_sort_key)
    return {_index_to_alpha_id(idx): label for idx, label in enumerate(ordered)}


def build_blind_judgment_spec(
    *,
    name: str = "blind_select",
    candidate_ids: Sequence[str] = (),
    failure_policy: FailurePolicy,
    max_tokens: int,
    max_attempts: int = 2,
    fallback: Callable[[], Any] | None = None,
    retry_policy: RetryPolicy | None = None,
    enable_thinking: bool = False,
    temperature: float = 0.0,
    tool_name: str = "submit_blind_choice",
    chat_options_overrides: Mapping[str, Any] | None = None,
) -> JudgmentSpec:
    """构造用于成对/多候选匿名盲选的极简 `JudgmentSpec`（严守显式 `failure_policy` 与 `max_tokens` 红线）。

    当传入 `candidate_ids` 时，会自动在工具 JSON Schema 中收紧 `winner` 枚举，并附加校验回调
    以确保模型仅能选择合法匿名 ID；未命中时返回可操作反馈以便下一次重试自我纠偏。
    """
    allowed_ids = tuple(candidate_ids)
    if allowed_ids:
        if any(not isinstance(cid, str) or not cid.strip() for cid in allowed_ids):
            raise ValueError("candidate_ids 必须全部为非空字符串")
        if len(set(allowed_ids)) != len(allowed_ids):
            raise ValueError("candidate_ids 存在重复匿名 ID")
    if not tool_name or not tool_name.strip():
        raise ValueError("tool_name 必须为非空字符串")

    winner_schema: dict[str, Any] = {
        "type": "string",
        "description": "胜出的匿名候选标识",
    }
    if allowed_ids:
        winner_schema["enum"] = list(allowed_ids)

    tool_schema: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": "提交匿名候选盲选裁决结果",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "winner": winner_schema,
                        "reason": {
                            "type": "string",
                            "description": "简要判别依据",
                        },
                    },
                    "required": ["winner"],
                },
            },
        }
    ]

    allowed_set = frozenset(allowed_ids)

    def _validate(args: Any) -> Verdict:
        if not isinstance(args, Mapping):
            return Verdict(ok=False, feedback="工具参数必须为包含 winner 字段的 JSON 对象。")
        winner = args.get("winner")
        if not isinstance(winner, str) or not winner.strip():
            return Verdict(ok=False, feedback="缺少有效的 winner 字符串字段。")
        if allowed_set and winner not in allowed_set:
            choices = ", ".join(allowed_ids)
            return Verdict(ok=False, feedback=f"winner={winner!r} 不在合法匿名候选集合 [{choices}] 中。")
        return Verdict(ok=True)

    return JudgmentSpec(
        name=name,
        output="tool",
        output_tool=tool_schema,
        max_attempts=max_attempts,
        failure_policy=failure_policy,
        max_tokens=max_tokens,
        fallback=fallback,
        validate=_validate,
        retry_policy=retry_policy,
        enable_thinking=enable_thinking,
        temperature=temperature,
        chat_options_overrides=chat_options_overrides,
    )
