"""Cohere Rerank (`/v1/rerank`) 协议适配器，支持 Fail-Open 原序降级。"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import httpx

from tidaltolabs.agent_llm.adapters.base import build_request_headers
from tidaltolabs.agent_llm.types import ModelSpec, ProviderConfig, RerankItem, RerankResult


class CohereRerankAdapter:
    """行业通用 `/v1/rerank` 适配器，兼容 Cohere / vLLM / BGE-Reranker / Jina / SiliconFlow。"""

    def _endpoint(self, provider: ProviderConfig, model: ModelSpec) -> str:
        explicit = model.compat.get("endpoint_path")
        base = provider.base_url.rstrip("/")
        if explicit:
            path = str(explicit)
            if not path.startswith("/"):
                path = f"/{path}"
            return f"{base}{path}"
        # 未显式指定 endpoint_path 时，若 base_url 已以 /v1 结尾则避免拼成 /v1/v1/rerank
        path = "/rerank" if base.endswith("/v1") else "/v1/rerank"
        return f"{base}{path}"

    @staticmethod
    def _fallback_order(
        documents: Sequence[str],
        top_n: int | None,
        err: str,
        model_name: str,
        started: float,
    ) -> RerankResult:
        limit = len(documents) if top_n is None else max(0, min(top_n, len(documents)))
        items = tuple(
            RerankItem(index=i, score=0.0, document=documents[i])
            for i in range(limit)
        )
        return RerankResult(
            ok=True,
            items=items,
            model=model_name,
            latency_ms=int((time.monotonic() - started) * 1000),
            error_code=err,
            fallback_used=True,
        )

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
        started = time.monotonic()
        if not documents:
            return RerankResult(ok=True, model=model.model_name)

        fail_open = bool(model.compat.get("fail_open", True))
        return_docs = bool(model.compat.get("return_documents", False))
        url = self._endpoint(provider, model)
        headers = build_request_headers(provider)
        params = provider.auth.build_query_params()

        body: dict[str, Any] = {
            "model": model.model_name,
            "query": query,
            "documents": list(documents),
            "return_documents": return_docs,
        }
        if top_n is not None:
            body["top_n"] = int(top_n)

        try:
            resp = await client.post(
                url,
                headers=headers,
                params=params,
                json=body,
                timeout=provider.timeout_ms / 1000.0,
            )
        except httpx.TimeoutException:
            if fail_open:
                return self._fallback_order(documents, top_n, "RERANK_TIMEOUT", model.model_name, started)
            return RerankResult(ok=False, error_code="RERANK_TIMEOUT", model=model.model_name)
        except (httpx.StreamError, httpx.RequestError):
            if fail_open:
                return self._fallback_order(documents, top_n, "RERANK_NETWORK_ERROR", model.model_name, started)
            return RerankResult(ok=False, error_code="RERANK_NETWORK_ERROR", model=model.model_name)

        if resp.status_code < 200 or resp.status_code >= 300:
            code = f"RERANK_HTTP_{resp.status_code}"
            if fail_open:
                return self._fallback_order(documents, top_n, code, model.model_name, started)
            return RerankResult(ok=False, error_code=code, model=model.model_name)

        try:
            data = resp.json()
        except (ValueError, httpx.StreamError):
            if fail_open:
                return self._fallback_order(documents, top_n, "RERANK_INVALID_JSON", model.model_name, started)
            return RerankResult(ok=False, error_code="RERANK_INVALID_JSON", model=model.model_name)
        if not isinstance(data, dict):
            if fail_open:
                return self._fallback_order(documents, top_n, "RERANK_INVALID_JSON", model.model_name, started)
            return RerankResult(ok=False, error_code="RERANK_INVALID_JSON", model=model.model_name)
        raw_results = data.get("results") or data.get("data") or []
        parsed: list[RerankItem] = []
        for entry in raw_results:
            idx = int(entry.get("index", 0))
            doc_val = entry.get("document")
            if isinstance(doc_val, dict):
                doc_text: str | None = doc_val.get("text")
            elif doc_val is not None:
                doc_text = str(doc_val)
            else:
                doc_text = None
            if doc_text is None and 0 <= idx < len(documents):
                doc_text = documents[idx]
            raw_score = entry.get("relevance_score") if "relevance_score" in entry else entry.get("score", 0.0)
            parsed.append(
                RerankItem(
                    index=idx,
                    score=float(raw_score),
                    document=doc_text,
                )
            )
        parsed.sort(key=lambda it: it.score, reverse=True)
        if top_n is not None:
            parsed = parsed[: max(0, int(top_n))]

        return RerankResult(
            ok=True,
            items=tuple(parsed),
            model=model.model_name,
            latency_ms=int((time.monotonic() - started) * 1000),
        )
