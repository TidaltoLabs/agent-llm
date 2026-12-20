"""Embedding 与 Rerank 协议适配器单元测试。"""

from __future__ import annotations

import json

import httpx

from tidaltolabs.agent_llm import (
    LlmKitConfig,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
)


async def test_embedding_batching_and_rerank_with_fail_open() -> None:
    """验证 openai-embeddings 分批向量化、cohere-rerank 精排以及异常 Fail-Open 原序降级。"""
    embed_batches: list[int] = []
    rerank_should_fail = False

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/embeddings"):
            body = json.loads(req.content.decode("utf-8"))
            inputs = body["input"]
            embed_batches.append(len(inputs))
            return httpx.Response(
                200,
                json={
                    "data": [{"index": i, "embedding": [float(i), 1.0]} for i in range(len(inputs))],
                    "usage": {"prompt_tokens": len(inputs) * 2, "total_tokens": len(inputs) * 2},
                },
            )
        if req.url.path.endswith("/v1/rerank"):
            if rerank_should_fail:
                return httpx.Response(502, json={"error": "bad gateway"})
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 1, "relevance_score": 0.95},
                        {"index": 0, "relevance_score": 0.42},
                    ]
                },
            )
        return httpx.Response(404)

    cfg = LlmKitConfig(
        providers={"ret": ProviderConfig(id="ret", base_url="http://ret.local/v1")},
        models={
            "ret/emb": ModelSpec(
                id="ret/emb",
                provider="ret",
                model_name="bge-m3",
                kind="embedding",
                api="openai-embeddings",
                compat={"max_batch_size": 2, "dimensions": 2},
            ),
            "ret/rerank": ModelSpec(
                id="ret/rerank",
                provider="ret",
                model_name="bge-reranker",
                kind="rerank",
                api="cohere-rerank",
                compat={"fail_open": True},
            ),
            "ret/noop-rerank": ModelSpec(
                id="ret/noop-rerank",
                provider="ret",
                model_name="noop",
                kind="rerank",
                api="noop",
            ),
        },
        slots={
            "embedding.default": SlotBinding(slot="embedding.default", kind="embedding", primary="ret/emb"),
            "rerank.default": SlotBinding(slot="rerank.default", kind="rerank", primary="ret/rerank", fail_open=True),
            "rerank.noop": SlotBinding(slot="rerank.noop", kind="rerank", primary="ret/noop-rerank", fail_open=True),
        },
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))

    emb_res = await router.embedding("embedding.default").embed(["文本A", "文本B", "文本C"])
    assert emb_res.ok is True
    assert embed_batches == [2, 1]
    assert len(emb_res.vectors) == 3

    rr_res = await router.rerank("rerank.default").rerank("查询词", ["文档0", "文档1"], top_n=2)
    assert rr_res.ok is True and rr_res.fallback_used is False
    assert rr_res.items[0].index == 1 and rr_res.items[0].document == "文档1"

    rerank_should_fail = True
    fb_res = await router.rerank("rerank.default").rerank("查询词", ["文档0", "文档1"], top_n=1)
    assert fb_res.ok is True and fb_res.fallback_used is True
    assert fb_res.items[0].index == 0 and fb_res.items[0].document == "文档0"

    noop_res = await router.rerank("rerank.noop").rerank("查询词", ["文档0", "文档1"])
    assert noop_res.fallback_used is True and len(noop_res.items) == 2
    await client.aclose()


async def test_embedding_http_200_inline_error_raises_llm_error() -> None:
    """v1.2.0-rc.3 P2：OpenAiEmbeddingsAdapter 在 HTTP 200 内联 error 载荷时必须抛出 LlmError。"""
    import pytest

    from tidaltolabs.agent_llm import LlmError

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"error": {"code": 429, "message": "embedding rate limited"}},
        )

    cfg = LlmKitConfig(
        providers={"ret": ProviderConfig(id="ret", base_url="http://ret.local/v1")},
        models={
            "ret/emb": ModelSpec(
                id="ret/emb",
                provider="ret",
                model_name="bge-m3",
                kind="embedding",
                api="openai-embeddings",
            ),
        },
        slots={"embedding.default": SlotBinding(slot="embedding.default", kind="embedding", primary="ret/emb")},
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))
    try:
        with pytest.raises(LlmError) as exc_info:
            await router.embedding("embedding.default").embed(["测试"], disable_retry=True)
        assert exc_info.value.status_code == 429
        assert exc_info.value.retryable is True
    finally:
        await client.aclose()
