"""OpenAI Embeddings (`/embeddings`) 协议适配器，支持批量切片。"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import httpx

from tidaltolabs.agent_llm.adapters.base import (
    build_request_headers,
    parse_json_object,
    raise_for_http_error,
    raise_for_inline_error,
)
from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.types import EmbeddingResult, ModelSpec, ProviderConfig, TokenUsage


class OpenAiEmbeddingsAdapter:
    """标准 `/embeddings` 适配器，兼容 OpenAI / vLLM / Ollama / SiliconFlow / 百炼。"""

    def _endpoint(self, provider: ProviderConfig, model: ModelSpec) -> str:
        path = str(model.compat.get("endpoint_path") or "/embeddings")
        if not path.startswith("/"):
            path = f"/{path}"
        return f"{provider.base_url.rstrip('/')}{path}"

    async def embed(
        self,
        *,
        client: httpx.AsyncClient,
        provider: ProviderConfig,
        model: ModelSpec,
        texts: Sequence[str],
        dimensions: int | None = None,
    ) -> EmbeddingResult:
        started = time.monotonic()
        if not texts:
            return EmbeddingResult(ok=True, model=model.model_name)

        batch_size = max(1, int(model.compat.get("max_batch_size") or 64))
        eff_dim = dimensions if dimensions is not None else model.compat.get("dimensions")
        enc_fmt = str(model.compat.get("encoding_format") or "float")
        url = self._endpoint(provider, model)
        headers = build_request_headers(provider)
        params = provider.auth.build_query_params()

        all_vectors: list[tuple[float, ...]] = []
        prompt_tokens = 0
        total_tokens = 0

        text_list = list(texts)
        for i in range(0, len(text_list), batch_size):
            batch = text_list[i : i + batch_size]
            body: dict[str, Any] = {
                "model": model.model_name,
                "input": batch,
                "encoding_format": enc_fmt,
            }
            if eff_dim is not None:
                body["dimensions"] = int(eff_dim)

            try:
                resp = await client.post(
                    url,
                    headers=headers,
                    params=params,
                    json=body,
                    timeout=provider.timeout_ms / 1000.0,
                )
                raise_for_http_error(resp, provider.id, model.api)
                data = parse_json_object(resp, provider.id)
                raise_for_inline_error(data, provider.id, model.api)
            except httpx.TimeoutException as exc:
                raise LlmError("EMBEDDING_TIMEOUT", f"请求 {model.id} 超时", status_code=504, retryable=True) from exc
            except (httpx.StreamError, httpx.RequestError) as exc:
                raise LlmError(
                    "EMBEDDING_NETWORK_ERROR",
                    f"连接 {provider.id} 失败: {exc}",
                    status_code=503,
                    retryable=True,
                ) from exc

            items = sorted(data.get("data") or (), key=lambda x: int(x.get("index", 0)))
            for item in items:
                vec = item.get("embedding") or ()
                all_vectors.append(tuple(float(v) for v in vec))
            usage = data.get("usage") or {}
            if isinstance(usage, dict):
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                total_tokens += int(usage.get("total_tokens") or 0)

        return EmbeddingResult(
            ok=True,
            vectors=tuple(all_vectors),
            model=model.model_name,
            usage=TokenUsage(prompt_tokens=prompt_tokens, total_tokens=total_tokens),
            latency_ms=int((time.monotonic() - started) * 1000),
        )
