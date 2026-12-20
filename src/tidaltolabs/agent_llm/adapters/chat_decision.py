"""元协议桥接适配器：复用任意已注册 Chat 模型执行结构化 JSON 决策判定。"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import re
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx

from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.types import (
    ChatOptions,
    DecisionAnswer,
    DecisionDiagnostics,
    DecisionQuestion,
    DecisionResult,
    LlmMessage,
    ModelSpec,
    ProviderConfig,
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_TEMPLATE_PLACEHOLDER_RE = re.compile(r"\{(state|questions)\}")


async def decide_via_chat_client(
    chat_client: Any,
    *,
    state: Mapping[str, Any] | str,
    questions: Mapping[str, DecisionQuestion],
    model_name: str = "chat",
    enable_thinking: bool = False,
    max_tokens: int = 512,
    min_label_mass: float | None = None,
    timeout_sec: float | None = None,
    prompt_template: str | None = None,
) -> DecisionResult:
    """直接复用任意兼容 `complete()` 的 ChatClient 执行结构化 JSON 决策判定。"""
    _ = min_label_mass
    started = time.monotonic()
    if not questions:
        return DecisionResult(ok=True, model=model_name, native_probability=False)

    try:
        prompt = ChatStructuredDecisionAdapter._build_prompt(state, questions, prompt_template=prompt_template)
        complete_kwargs: dict[str, Any] = {
            "options": ChatOptions(
                enable_thinking=enable_thinking,
                temperature=0.0,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            ),
        }
        if "disable_retry" in inspect.signature(chat_client.complete).parameters:
            complete_kwargs["disable_retry"] = True
        coro = chat_client.complete(
            [LlmMessage.text("user", prompt)],
            **complete_kwargs,
        )
        eff_timeout = max(0.2, float(timeout_sec)) if timeout_sec is not None else None
        resp = await asyncio.wait_for(coro, timeout=eff_timeout) if eff_timeout is not None else await coro
    except asyncio.TimeoutError:
        return DecisionResult(
            ok=False,
            latency_ms=int((time.monotonic() - started) * 1000),
            error_code="DECISION_TIMEOUT",
            model=model_name,
            native_probability=False,
        )
    except LlmError as exc:
        if exc.error_code == "ROUTER_CLOSED":
            raise
        err_code = "DECISION_TIMEOUT" if exc.error_code == "LLM_TIMEOUT" else "DECISION_CHAT_FALLBACK_FAILED"
        return DecisionResult(
            ok=False,
            latency_ms=int((time.monotonic() - started) * 1000),
            error_code=err_code,
            model=model_name,
            native_probability=False,
        )
    except Exception:
        return DecisionResult(
            ok=False,
            latency_ms=int((time.monotonic() - started) * 1000),
            error_code="DECISION_CHAT_FALLBACK_FAILED",
            model=model_name,
            native_probability=False,
        )

    parsed = ChatStructuredDecisionAdapter._extract_json(resp.content)
    if parsed is None:
        return DecisionResult(
            ok=False,
            input_tokens=resp.usage.prompt_tokens,
            latency_ms=int((time.monotonic() - started) * 1000),
            error_code="DECISION_CHAT_INVALID_JSON",
            model=model_name,
            native_probability=False,
        )

    def _parse_opt_float(val: Any) -> float | None:
        if val is None:
            return None
        if isinstance(val, bool):
            raise ValueError("Boolean value cannot be used as a numeric field")
        num = float(val)
        if not math.isfinite(num):
            raise ValueError(f"Non-finite float value: {val!r}")
        return num

    answers: dict[str, DecisionAnswer] = {}
    try:
        for qname, qdef in questions.items():
            item = parsed.get(qname)
            if not isinstance(item, Mapping):
                continue
            choice_val = str(item["choice"]).strip() if item.get("choice") is not None else None
            noul_val = _parse_opt_float(item.get("noul"))
            score_val = _parse_opt_float(item.get("score"))
            # 按题目类型校验必须字段有效，缺失对应结果键时跳过（避免把空 {} 当作高置信度放行）
            if qdef.type == "choice" and not choice_val:
                continue
            if qdef.type == "noul" and noul_val is None:
                continue
            if qdef.type == "score" and score_val is None:
                continue
            parsed_conf = _parse_opt_float(item.get("confidence"))
            conf = parsed_conf if parsed_conf is not None else 0.7
            answers[qname] = DecisionAnswer(
                name=qname,
                qtype=qdef.type,
                choice=choice_val,
                noul=noul_val,
                score=score_val,
                confidence=conf,
                diagnostics=DecisionDiagnostics(diagnostics_available=False, healthy=True),
                uncertain=conf < 0.6,
                native_probability=False,
            )
    except (TypeError, ValueError):
        return DecisionResult(
            ok=False,
            input_tokens=resp.usage.prompt_tokens,
            latency_ms=int((time.monotonic() - started) * 1000),
            error_code="DECISION_CHAT_INVALID_JSON",
            model=model_name,
            native_probability=False,
        )

    if questions and not answers:
        return DecisionResult(
            ok=False,
            answers={},
            input_tokens=resp.usage.prompt_tokens,
            latency_ms=int((time.monotonic() - started) * 1000),
            error_code="DECISION_CHAT_INVALID_JSON",
            model=model_name,
            native_probability=False,
        )

    return DecisionResult(
        ok=True,
        answers=answers,
        input_tokens=resp.usage.prompt_tokens,
        latency_ms=int((time.monotonic() - started) * 1000),
        model=model_name,
        native_probability=False,
    )


class ChatStructuredDecisionAdapter:
    """`chat-structured-decision` 适配器：在无独立 System One 集群时复用轻量 Chat 模型降级判定。"""

    @staticmethod
    def _build_prompt(
        state: Mapping[str, Any] | str,
        questions: Mapping[str, DecisionQuestion],
        *,
        prompt_template: str | None = None,
    ) -> str:
        """构造语言中性英文默认结构化决策提示词（支持通过 `prompt_template` 自定义模板）。"""
        state_text = json.dumps(state, ensure_ascii=False) if isinstance(state, Mapping) else str(state)
        q_desc: dict[str, Any] = {}
        for qname, q in questions.items():
            entry: dict[str, Any] = {"type": q.type, "instructions": q.instructions}
            if q.criteria is not None:
                entry["criteria"] = q.criteria
            q_desc[qname] = entry

        questions_json = json.dumps(q_desc, ensure_ascii=False)
        if prompt_template:
            # 单趟正则仅替换 {state} 与 {questions} 字面量，防止 JSON 示例花括号触发 KeyError 或二次替换
            replacements = {"state": state_text, "questions": questions_json}
            return _TEMPLATE_PLACEHOLDER_RE.sub(lambda m: replacements[m.group(1)], prompt_template)
        return (
            "You are a strict structured classification and scoring engine. "
            "Answer each question based on the input state and output ONLY a single JSON object "
            "whose keys match the question names.\n"
            "Output schema rules:\n"
            '- type="choice": {"choice": "<key>", "confidence": 0.0..1.0}\n'
            '- type="noul": {"noul": 0.0..1.0, "confidence": 0.0..1.0}\n'
            '- type="score": {"score": <number in 0..len-1>, "confidence": 0.0..1.0}\n\n'
            f"Input state:\n{state_text}\n\n"
            f"Questions:\n{questions_json}"
        )

    @staticmethod
    def _extract_json(raw: str) -> dict[str, Any] | None:
        text = (raw or "").strip()
        if not text:
            return None
        match = _JSON_BLOCK_RE.search(text)
        if match:
            text = match.group(1).strip()
        try:
            loaded = json.loads(text)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(text):
            if ch != "{":
                continue
            try:
                loaded, _ = decoder.raw_decode(text[idx:])
                if isinstance(loaded, dict):
                    return loaded
            except json.JSONDecodeError:
                continue
        return None

    async def decide(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        provider: ProviderConfig | None = None,
        model: ModelSpec,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, DecisionQuestion],
        min_label_mass: float | None = None,
        router_resolver: Callable[[str], Any] | None = None,
        timeout_sec: float | None = None,
    ) -> DecisionResult:
        _ = (client, provider)
        if not questions:
            return DecisionResult(ok=True, model=model.model_name, native_probability=False)

        target_id = str(model.compat.get("target_chat_model") or "")
        if not target_id or router_resolver is None:
            return DecisionResult(
                ok=False,
                latency_ms=0,
                error_code="DECISION_CHAT_TARGET_MISSING",
                model=model.model_name,
                native_probability=False,
            )

        try:
            chat_client = router_resolver(target_id)
        except LlmError as exc:
            if exc.error_code == "ROUTER_CLOSED":
                raise
            return DecisionResult(
                ok=False,
                latency_ms=0,
                error_code="DECISION_CHAT_FALLBACK_FAILED",
                model=target_id,
                native_probability=False,
            )
        except Exception:
            return DecisionResult(
                ok=False,
                latency_ms=0,
                error_code="DECISION_CHAT_FALLBACK_FAILED",
                model=target_id,
                native_probability=False,
            )

        return await decide_via_chat_client(
            chat_client,
            state=state,
            questions=questions,
            model_name=target_id,
            enable_thinking=bool(model.compat.get("enable_thinking", False)),
            max_tokens=int(model.compat.get("max_tokens") or 512),
            min_label_mass=min_label_mass,
            timeout_sec=timeout_sec,
            prompt_template=model.compat.get("prompt_template"),
        )
