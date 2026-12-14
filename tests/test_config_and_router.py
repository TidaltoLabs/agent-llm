"""配置加载、环境变量解析、热重载与槽位路由单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from tidaltolabs.agent_llm import (
    AuthConfig,
    CallbackConfigSource,
    FileConfigSource,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelNotFoundError,
    ModelSpec,
    ProviderConfig,
    ProviderConfigError,
    SlotBinding,
    SlotNotFoundError,
    StaticConfigSource,
    UnsupportedWireApiError,
    load_config_file,
    parse_config_dict,
)


def _sample_dict() -> dict[str, object]:
    return {
        "providers": [
            {
                "id": "p1",
                "base_url": "https://api.example.com/v1",
                "auth": {"type": "bearer", "token": "${env:TEST_API_KEY}"},
            }
        ],
        "models": [
            {
                "id": "p1/m1",
                "provider": "p1",
                "model_name": "model-a",
                "kind": "chat",
                "api": "openai-completions",
            },
            {
                "id": "p1/m2",
                "provider": "p1",
                "model_name": "model-b",
                "kind": "chat",
                "api": "openai-completions",
            },
        ],
        "slots": {
            "chat.main": {"kind": "chat", "primary": "p1/m1", "fallbacks": ["p1/m2"]},
        },
    }


def test_parse_yaml_and_json_with_env_masking(tmp_path: Path) -> None:
    """支持 YAML/JSON 解析、${env:VAR} 替换及 AuthConfig 脱敏 repr。"""
    cfg = parse_config_dict(_sample_dict(), environ={"TEST_API_KEY": "secret-123"})
    assert cfg.providers["p1"].auth.token == "secret-123"
    assert "secret-123" not in repr(cfg.providers["p1"].auth)

    json_file = tmp_path / "llm.json"
    json_file.write_text(json.dumps(_sample_dict()), encoding="utf-8")
    loaded = load_config_file(json_file, environ={"TEST_API_KEY": "secret-xyz"})
    assert loaded.slots["chat.main"].fallbacks == ("p1/m2",)

    with pytest.raises(ProviderConfigError):
        parse_config_dict(_sample_dict(), environ={})


async def test_router_fallback_reload_and_errors(tmp_path: Path) -> None:
    """验证槽位降级链、热 reload 与越界异常。"""
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        calls.append(body["model"])
        if body["model"] == "model-a":
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(
            200,
            json={
                "model": "model-b",
                "choices": [{"finish_reason": "stop", "message": {"content": "降级成功"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = parse_config_dict(_sample_dict(), environ={"TEST_API_KEY": "tok"})
    router = await LlmRouter.from_source(StaticConfigSource(cfg), http_client=client)

    resp = await router.chat("chat.main").complete([LlmMessage.text("user", "hi")])
    assert resp.content == "降级成功"
    assert calls == ["model-a", "model-b"]
    assert router.chat("chat.main").model.id == "p1/m1"

    # 测试不存在的槽位、模型与协议
    with pytest.raises(SlotNotFoundError):
        _ = router.chat("chat.missing").model
    with pytest.raises(ModelNotFoundError):
        _ = router.chat_by_model("p1/unknown").model
    with pytest.raises(UnsupportedWireApiError):
        router.wire_registry.get_chat("unknown-wire")

    # 测试热 reload 与 CallbackConfigSource
    new_cfg = LlmKitConfig(
        providers={
            "p1": ProviderConfig(id="p1", base_url="https://api2.example.com", auth=AuthConfig(type="none"))
        },
        models={
            "p1/m1": ModelSpec(
                id="p1/m1",
                provider="p1",
                model_name="m-new",
                kind="chat",
                api="openai-completions",
            )
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p1/m1")},
    )
    cb_source = CallbackConfigSource(lambda: _async_return(new_cfg))
    router2 = await LlmRouter.from_source(cb_source)
    await router2.reload(cfg)
    await router2.aclose()

    f_cfg = tmp_path / "c.json"
    f_cfg.write_text(json.dumps(_sample_dict()), encoding="utf-8")
    f_source = FileConfigSource(f_cfg, poll_interval_sec=0.2, environ={"TEST_API_KEY": "k"})
    r3 = await LlmRouter.from_source(f_source, watch=True)
    await r3.aclose()
    await client.aclose()


async def _async_return(val: LlmKitConfig) -> LlmKitConfig:
    return val


async def test_dict_config_from_file_v1_dedup_and_rerank_fallback(tmp_path: Path) -> None:
    """验证字典映射式配置、from_file、/v1 前缀消重与 Rerank 主模型失败切换至备模型。"""
    import tidaltolabs.agent_llm as pkg
    from tidaltolabs.agent_llm import DecisionQuestion

    assert pkg.__version__ == "1.0.0b5"

    dict_cfg = {
        "providers": {
            "p_v1": {"base_url": "http://svc.local/v1", "auth": {"type": "none"}},
        },
        "models": {
            "p_v1/dec": {"provider": "p_v1", "model_name": "sys1", "kind": "decision", "api": "systemone"},
            "p_v1/rr_bad": {"provider": "p_v1", "model_name": "bge-bad", "kind": "rerank", "api": "cohere-rerank"},
            "p_v1/rr_ok": {"provider": "p_v1", "model_name": "bge-ok", "kind": "rerank", "api": "cohere-rerank"},
        },
        "slots": {
            "decision.default": {"kind": "decision", "primary": "p_v1/dec", "fail_open": True},
            "rerank.default": {
                "kind": "rerank",
                "primary": "p_v1/rr_bad",
                "fallbacks": ["p_v1/rr_ok"],
                "fail_open": True,
            },
        },
    }
    cfg_file = tmp_path / "dict.yaml"
    cfg_file.write_text(json.dumps(dict_cfg), encoding="utf-8")

    seen_paths: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append(req.url.path)
        if req.url.path == "/v1/systemone":
            return httpx.Response(200, json={"answers": {"q1": {"noul": 0.88, "confidence": 0.9}}})
        if req.url.path == "/v1/rerank":
            body = json.loads(req.content.decode("utf-8"))
            if body["model"] == "bge-bad":
                return httpx.Response(503, json={"error": "bad"})
            return httpx.Response(
                200,
                json={"results": [{"index": 1, "relevance_score": 0.95}]},
            )
        return httpx.Response(404)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter.from_file(cfg_file, http_client=http)

    dec_res = await router.decision().decide(
        {"q": "ok"},
        {"q1": DecisionQuestion(type="noul", instructions="判断")},
    )
    assert dec_res.ok and dec_res.get("q1") is not None

    rr_res = await router.rerank().rerank("查询", ["doc0", "doc1"])
    assert rr_res.ok and rr_res.fallback_used is False
    assert rr_res.items[0].index == 1
    assert seen_paths == ["/v1/systemone", "/v1/rerank", "/v1/rerank"]

    await http.aclose()
    await router.aclose()


async def test_router_ping_endpoints_and_fail_open() -> None:
    """验证 LlmRouter.ping 与客户端 ping() 对 /v1 去重、模型可用性判定及异常 Fail-Open。"""
    visited: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        visited.append(req.url.path)
        if req.url.path == "/v1/models" and req.headers.get("authorization") == "Bearer chat-tok":
            return httpx.Response(200, json={"data": [{"id": "qwen3.8"}, {"id": "other"}]})
        if req.url.path == "/v1/models" and req.headers.get("x-api-key") == "d3-bad":
            return httpx.Response(401, json={"error": "unauthorized"})
        return httpx.Response(503)

    cfg = LlmKitConfig(
        providers={
            "vllm": ProviderConfig(
                id="vllm",
                base_url="http://llm.local/v1",
                auth=AuthConfig(type="bearer", token="chat-tok"),
            ),
            "dec": ProviderConfig(
                id="dec",
                base_url="http://dec.local",
                auth=AuthConfig(type="header", header_name="x-api-key", token="d3-bad"),
            ),
        },
        models={
            "vllm/qwen": ModelSpec(
                id="vllm/qwen",
                provider="vllm",
                model_name="qwen3.8",
                kind="chat",
                api="openai-completions",
            ),
            "dec/d3": ModelSpec(
                id="dec/d3",
                provider="dec",
                model_name="d3",
                kind="decision",
                api="systemone",
            ),
            "dec/noop": ModelSpec(id="dec/noop", provider="dec", model_name="noop", kind="decision", api="noop"),
        },
        slots={
            "chat.main": SlotBinding(slot="chat.main", kind="chat", primary="vllm/qwen"),
            "decision.default": SlotBinding(slot="decision.default", kind="decision", primary="dec/d3", fail_open=True),
            "decision.off": SlotBinding(slot="decision.off", kind="decision", primary="dec/noop", fail_open=True),
        },
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, http_client=http)

    p_chat = await router.chat("chat.main").ping(timeout_sec=1.5)
    assert p_chat.ok is True
    assert p_chat.model_available is True
    assert p_chat.models == ("qwen3.8", "other")

    p_model = await router.chat_by_model("vllm/qwen").ping()
    assert p_model.ok is True and p_model.model_available is True

    p_dec = await router.decision("decision.default").ping()
    assert p_dec.ok is False and p_dec.error_code == "PING_HTTP_401"

    p_noop = await router.decision("decision.off").ping()
    assert p_noop.ok is False and p_noop.error_code == "MODEL_NOOP"

    p_missing = await router.ping("chat.unknown")
    assert p_missing.ok is False and p_missing.error_code == "SLOT_NOT_FOUND"
    assert visited == ["/v1/models", "/v1/models", "/v1/models"]

    await http.aclose()
    await router.aclose()
