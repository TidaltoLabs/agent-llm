"""空操作（noop）适配器，用于无决策/精排部署环境与单测隔离。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx

from tidaltolabs.agent_llm.types import (
    DecisionQuestion,
    DecisionResult,
    ModelSpec,
    PingResult,
    ProviderConfig,
    RerankItem,
    RerankResult,
)


class NoopDecisionAdapter:
    """`noop` 决策适配器：零网络开销，安全返回空评估集（Fail-Open）。"""

    ping_requires_client: bool = False

    async def ping(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        provider: ProviderConfig,
        model: ModelSpec,
        preset: Any | None = None,
        timeout_sec: float | None = None,
    ) -> PingResult:
        del client, provider, preset, timeout_sec
        return PingResult(ok=False, model=model.model_name, error_code="MODEL_NOOP")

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
        _ = (client, provider, state, questions, min_label_mass, router_resolver, timeout_sec)
        return DecisionResult(ok=False, error_code="DECISION_NOOP", model=model.model_name, native_probability=False)


class NoopRerankAdapter:
    """`noop` 精排适配器：保持输入文档原序返回。"""

    ping_requires_client: bool = False

    async def ping(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        provider: ProviderConfig,
        model: ModelSpec,
        preset: Any | None = None,
        timeout_sec: float | None = None,
    ) -> PingResult:
        del client, provider, preset, timeout_sec
        return PingResult(ok=False, model=model.model_name, error_code="MODEL_NOOP")

    async def rerank(
        self,
        *,
        client: httpx.AsyncClient,
        provider: ProviderConfig,
        model: ModelSpec,
        query: str,
        documents: Sequence[str],
        top_n: int | None = None,
    ) -> RerankResult:
        limit = len(documents) if top_n is None else max(0, min(top_n, len(documents)))
        items = tuple(RerankItem(index=i, score=0.0, document=documents[i]) for i in range(limit))
        return RerankResult(ok=True, items=items, model=model.model_name, fallback_used=True)
