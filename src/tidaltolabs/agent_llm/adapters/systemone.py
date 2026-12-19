"""通用 System One (`/v1/systemone`) 决策协议适配器。

兼容 Jev、Decision 系列、vLLM `/v1/systemone` 及任意第三方实现的 System One 端点：
- 支持 `choice` / `noul` / `score` 三大评估原语；
- 自动对超过 `max_questions`（默认 64）的题组切片并发执行并合并；
- 诊断字段（`label_mass` / `argmax_is_label`）按可选兼容解析，不强绑定特定服务端实现；
- 全链路 Fail-Open：异常或超时返回 `DecisionResult(ok=False, error_code=...)`。
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx

from tidaltolabs.agent_llm.adapters.base import build_request_headers
from tidaltolabs.agent_llm.types import (
    DecisionAnswer,
    DecisionDiagnostics,
    DecisionQuestion,
    DecisionResult,
    ModelSpec,
    ProviderConfig,
)


class SystemOneAdapter:
    """通用 System One 结构化概率决策适配器（显式注册使用，支持有界批次并发）。"""

    def __init__(self, *, max_concurrency: int = 8) -> None:
        """初始化 SystemOneAdapter；`max_concurrency` 必须为 >= 1 的整数。"""
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError(f"SystemOneAdapter.max_concurrency 必须为 >= 1 的整数，实际：{max_concurrency!r}")
        self._max_concurrency = max_concurrency

    def _endpoint(self, provider: ProviderConfig, model: ModelSpec) -> str:
        explicit = model.compat.get("endpoint_path")
        base = provider.base_url.rstrip("/")
        if explicit:
            path = str(explicit)
            if not path.startswith("/"):
                path = f"/{path}"
            return f"{base}{path}"
        # 未显式指定 endpoint_path 时，若 base_url 已以 /v1 结尾则避免拼成 /v1/v1/systemone
        path = "/systemone" if base.endswith("/v1") else "/v1/systemone"
        return f"{base}{path}"

    @staticmethod
    def _serialize_question(q: DecisionQuestion) -> dict[str, Any]:
        item: dict[str, Any] = {
            "type": q.type,
            "instructions": q.instructions,
        }
        if q.criteria is not None:
            item["criteria"] = q.criteria
        return item

    @staticmethod
    def _map_http_status_error(status_code: int) -> str:
        if status_code == 401:
            return "DECISION_UNAUTHORIZED"
        if status_code == 400:
            return "DECISION_BAD_REQUEST"
        if status_code == 404:
            return "DECISION_NOT_FOUND"
        if status_code == 429 or status_code >= 500:
            return "DECISION_UPSTREAM_ERROR"
        return f"DECISION_HTTP_{status_code}"

    @staticmethod
    def _safe_float(val: Any, default: float | None = None) -> float | None:
        if val is None or isinstance(val, bool):
            return default
        try:
            f = float(val)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(f):  # 拦截 NaN / inf / -inf
            return default
        return f

    @staticmethod
    def _safe_int(val: Any, default: int = 0) -> int:
        if val is None or isinstance(val, bool):
            return default
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _parse_answer(
        name: str,
        qtype: str,
        raw: Mapping[str, Any],
        min_label_mass: float,
        *,
        top_level_diag: Any = None,
        require_diagnostics: bool = False,
    ) -> DecisionAnswer:
        diag_raw = raw.get("diagnostics") if raw.get("diagnostics") is not None else top_level_diag
        if isinstance(diag_raw, Mapping) and (
            "label_mass" in diag_raw or "argmax_is_label" in diag_raw
        ):
            label_mass = SystemOneAdapter._safe_float(diag_raw.get("label_mass"), 0.0) or 0.0
            argmax_ok = bool(diag_raw.get("argmax_is_label", False))
            healthy = argmax_ok and label_mass >= min_label_mass
            diag = DecisionDiagnostics(
                diagnostics_available=True,
                label_mass=label_mass,
                argmax_is_label=argmax_ok,
                healthy=healthy,
            )
            # 质检硬防线：服务端即使返回 uncertain=False，本地 healthy=False 时仍必须维持 uncertain=True
            uncertain = bool(raw.get("uncertain", False)) or (not healthy)
        elif require_diagnostics:
            # 强质检模式下缺失诊断质检对象一律标记为不可信
            diag = DecisionDiagnostics(diagnostics_available=False, healthy=False)
            uncertain = True
        else:
            diag = DecisionDiagnostics(diagnostics_available=False, healthy=True)
            uncertain = bool(raw.get("uncertain", False))

        probs_raw = raw.get("probabilities") or {}
        probs: dict[str, float] = {}
        if isinstance(probs_raw, Mapping):
            for k, v in probs_raw.items():
                parsed_v = SystemOneAdapter._safe_float(v)
                if parsed_v is not None:
                    probs[str(k)] = parsed_v
        legend_raw = raw.get("legend") or {}
        legend = {str(k): str(v) for k, v in legend_raw.items()} if isinstance(legend_raw, Mapping) else {}

        return DecisionAnswer(
            name=name,
            qtype=qtype,  # type: ignore[arg-type]
            choice=str(raw["choice"]) if raw.get("choice") is not None else None,
            noul=SystemOneAdapter._safe_float(raw.get("noul")),
            score=SystemOneAdapter._safe_float(raw.get("score")),
            confidence=SystemOneAdapter._safe_float(raw.get("confidence"), 0.0) or 0.0,
            probabilities=probs,
            legend=legend,
            diagnostics=diag,
            uncertain=uncertain,
            native_probability=True,
        )

    async def _run_batch(
        self,
        *,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        params: dict[str, str],
        timeout_sec: float,
        state: Mapping[str, Any] | str,
        batch: list[tuple[str, DecisionQuestion]],
        min_label_mass: float,
        model_name: str,
        include_model: bool,
        require_diagnostics: bool,
    ) -> tuple[bool, dict[str, DecisionAnswer], int, str, str]:
        body: dict[str, Any] = {
            "state": state,
            "questions": {k: self._serialize_question(q) for k, q in batch},
        }
        if include_model and model_name:
            body["model"] = model_name
        try:
            resp = await client.post(url, headers=headers, params=params, json=body, timeout=timeout_sec)
        except httpx.TimeoutException:
            return False, {}, 0, "DECISION_TIMEOUT", model_name
        except (httpx.RequestError, httpx.StreamError):
            return False, {}, 0, "DECISION_NETWORK_ERROR", model_name

        if resp.status_code < 200 or resp.status_code >= 300:
            return False, {}, 0, self._map_http_status_error(resp.status_code), model_name

        try:
            data = resp.json()
        except Exception:
            return False, {}, 0, "DECISION_INVALID_JSON", model_name

        if not isinstance(data, Mapping):
            return False, {}, 0, "DECISION_INVALID_PAYLOAD", model_name

        raw_answers = data.get("answers") or data.get("results")
        if not isinstance(raw_answers, Mapping):
            return False, {}, 0, "DECISION_MISSING_ANSWERS", model_name

        raw_diag_map = data.get("diagnostics")
        top_diag_map = raw_diag_map if isinstance(raw_diag_map, Mapping) else {}

        answers: dict[str, DecisionAnswer] = {}
        for qname, qdef in batch:
            item = raw_answers.get(qname)
            if isinstance(item, Mapping):
                answers[qname] = self._parse_answer(
                    qname,
                    qdef.type,
                    item,
                    min_label_mass,
                    top_level_diag=top_diag_map.get(qname),
                    require_diagnostics=require_diagnostics,
                )

        if not answers:
            return False, {}, 0, "DECISION_INVALID_RESPONSE", model_name

        usage = data.get("usage") or {}
        raw_in = (
            usage.get("prompt_tokens")
            if isinstance(usage, Mapping) and usage.get("prompt_tokens") is not None
            else (usage.get("input_tokens") if isinstance(usage, Mapping) else None)
        )
        in_tok = self._safe_int(raw_in)
        resp_model = str(data.get("model") or model_name)
        return True, answers, in_tok, "", resp_model

    async def decide(
        self,
        *,
        client: httpx.AsyncClient,
        provider: ProviderConfig,
        model: ModelSpec,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, DecisionQuestion],
        min_label_mass: float | None = None,
        router_resolver: Callable[[str], Any] | None = None,
        timeout_sec: float | None = None,
    ) -> DecisionResult:
        started = time.monotonic()
        if not questions:
            return DecisionResult(ok=True, model=model.model_name)

        max_q = max(1, int(model.compat.get("max_questions") or 64))
        eff_mass = float(
            min_label_mass
            if min_label_mass is not None
            else model.compat.get("default_min_label_mass", 0.90)
        )
        include_model = bool(model.compat.get("include_model_in_body", True))
        require_diag = bool(model.compat.get("require_diagnostics", False))
        url = self._endpoint(provider, model)
        headers = build_request_headers(provider)
        params = provider.auth.build_query_params()
        eff_timeout = max(0.2, float(timeout_sec)) if timeout_sec is not None else (provider.timeout_ms / 1000.0)

        items = list(questions.items())
        batches = [items[i : i + max_q] for i in range(0, len(items), max_q)]
        raw_conc = model.compat.get("max_concurrency")
        eff_conc = (
            raw_conc
            if isinstance(raw_conc, int) and not isinstance(raw_conc, bool) and raw_conc >= 1
            else self._max_concurrency
        )
        # 每次调用现场创建信号量，确保跨事件循环安全复用同一适配器实例
        sem = asyncio.Semaphore(eff_conc)

        async def _run_bounded(
            batch: list[tuple[str, DecisionQuestion]],
        ) -> tuple[bool, dict[str, DecisionAnswer], int, str, str]:
            async with sem:
                return await self._run_batch(
                    client=client,
                    url=url,
                    headers=headers,
                    params=params,
                    timeout_sec=eff_timeout,
                    state=state,
                    batch=batch,
                    min_label_mass=eff_mass,
                    model_name=model.model_name,
                    include_model=include_model,
                    require_diagnostics=require_diag,
                )

        results = await asyncio.gather(*[_run_bounded(b) for b in batches])

        merged: dict[str, DecisionAnswer] = {}
        total_in_tokens = 0
        resp_model = model.model_name
        for ok, part_answers, in_tok, err_code, batch_model in results:
            if batch_model:
                resp_model = batch_model
            if not ok:
                return DecisionResult(
                    ok=False,
                    answers=merged,
                    input_tokens=total_in_tokens,
                    latency_ms=int((time.monotonic() - started) * 1000),
                    error_code=err_code,
                    model=resp_model,
                    native_probability=True,
                )
            merged.update(part_answers)
            total_in_tokens += in_tok

        return DecisionResult(
            ok=True,
            answers=merged,
            input_tokens=total_in_tokens,
            latency_ms=int((time.monotonic() - started) * 1000),
            model=resp_model,
            native_probability=True,
        )


def register_systemone_adapter(
    target: Any,
    *,
    api: str = "systemone",
    adapter: SystemOneAdapter | None = None,
    max_concurrency: int = 8,
) -> SystemOneAdapter:
    """将 SystemOneAdapter 显式注册到 `LlmRouter` 或 `WireApiRegistry` 并返回适配器实例。"""
    inst = adapter if adapter is not None else SystemOneAdapter(max_concurrency=max_concurrency)
    wire_reg = getattr(target, "wire_registry", None)
    if wire_reg is not None and callable(getattr(wire_reg, "register_decision", None)):
        wire_reg.register_decision(api, inst)
        return inst
    if callable(getattr(target, "register_decision", None)):
        target.register_decision(api, inst)
        return inst
    raise TypeError(f"register_systemone_adapter 仅支持 LlmRouter 或 WireApiRegistry，收到：{type(target).__name__}")
