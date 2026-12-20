"""配置加载、环境变量解析、热重载与槽位路由单元测试。"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import threading
import time
import warnings
from collections.abc import AsyncIterator, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from tidaltolabs.agent_llm import (
    AuthConfig,
    CallbackConfigSource,
    FileConfigSource,
    LlmError,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelNotFoundError,
    ModelSpec,
    ProviderConfig,
    ProviderConfigError,
    RetryPolicy,
    RouterOptions,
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
    router = await LlmRouter.from_source(StaticConfigSource(cfg), options=RouterOptions(http_client=client))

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

    assert pkg.__version__ == "1.1.0rc2"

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

    from tidaltolabs.agent_llm.adapters.systemone import register_systemone_adapter

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter.from_file(cfg_file, options=RouterOptions(http_client=http))
    register_systemone_adapter(router)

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
    router = LlmRouter(cfg, options=RouterOptions(http_client=http))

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


async def test_stream_disable_retry_and_http_client_factory() -> None:
    """验证 RoutedChatClient.stream(disable_retry=True) 关闭传输重试，且支持自定义 http_client_factory。"""
    attempts = {"count": 0}
    borrowed_providers: list[str] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(503, json={"error": {"message": "upstream busy"}})

    @contextlib.asynccontextmanager
    async def client_factory(provider: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
        borrowed_providers.append(provider.id)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as cli:
            yield cli

    cfg = LlmKitConfig(
        providers={
            "vllm": ProviderConfig(
                id="vllm",
                base_url="http://llm.local/v1",
                auth=AuthConfig(type="bearer", token="tok"),
            )
        },
        models={
            "vllm/qwen": ModelSpec(
                id="vllm/qwen",
                provider="vllm",
                model_name="qwen3",
                kind="chat",
                api="openai-completions",
            )
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="vllm/qwen")},
    )
    router = LlmRouter(
        cfg,
        options=RouterOptions(
            http_client_factory=client_factory,
            retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.0, max_delay_seconds=0.0),
        ),
    )

    with pytest.raises(LlmError):
        async for _ in router.chat("chat.main").stream(
            [LlmMessage.text("user", "hi")],
            disable_retry=True,
        ):
            pass
    assert attempts["count"] == 1
    assert borrowed_providers == ["vllm"]

    attempts["count"] = 0
    with pytest.raises(LlmError):
        async for _ in router.chat("chat.main").stream(
            [LlmMessage.text("user", "hi")],
            disable_retry=False,
        ):
            pass
    assert attempts["count"] == 3
    await router.aclose()


def test_loop_isolated_clients_across_event_loops(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 loop_isolated_clients=True 在多次独立 asyncio.run() 下隔离并正确回收连接池。"""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "model": "qwen3",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    real_async_client = httpx.AsyncClient

    def _mock_async_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client)

    cfg = LlmKitConfig(
        providers={
            "vllm": ProviderConfig(
                id="vllm",
                base_url="http://llm.local/v1",
                auth=AuthConfig(type="bearer", token="tok"),
            )
        },
        models={
            "vllm/qwen": ModelSpec(
                id="vllm/qwen",
                provider="vllm",
                model_name="qwen3",
                kind="chat",
                api="openai-completions",
            )
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="vllm/qwen")},
    )
    router = LlmRouter(cfg, options=RouterOptions(loop_isolated_clients=True))
    seen_clients: list[httpx.AsyncClient] = []
    provider = cfg.providers["vllm"]

    async def _run_once() -> None:
        resp = await router.chat("chat.main").complete([LlmMessage.text("user", "ping")])
        assert resp.content == "ok"
        c = router._get_http_client(provider)
        seen_clients.append(c)
        assert router._get_http_client(provider) is c
        await router.aclose_current_loop()

    asyncio.run(_run_once())
    asyncio.run(_run_once())
    asyncio.run(router.aclose())
    assert len(seen_clients) == 2
    assert seen_clients[0] is not seen_clients[1]
    assert seen_clients[0].is_closed is True
    assert seen_clients[1].is_closed is True


def test_loop_isolated_clients_real_http_no_leak_without_per_run_aclose() -> None:
    """验证真实 HTTP keep-alive 下连续多次 asyncio.run() 不手动 aclose 也不会泄漏已关闭 loop 连接池。"""
    payload = json.dumps(
        {
            "id": "chatcmpl-real",
            "model": "qwen3",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    ).encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()

    try:
        cfg = LlmKitConfig(
            providers={
                "vllm": ProviderConfig(
                    id="vllm",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    auth=AuthConfig(type="bearer", token="tok"),
                )
            },
            models={
                "vllm/qwen": ModelSpec(
                    id="vllm/qwen",
                    provider="vllm",
                    model_name="qwen3",
                    kind="chat",
                    api="openai-completions",
                )
            },
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="vllm/qwen")},
        )
        router = LlmRouter(cfg, options=RouterOptions(loop_isolated_clients=True))
        clients_per_round: list[httpx.AsyncClient] = []

        async def _call_without_closing_router() -> None:
            resp = await router.chat("chat.main").complete([LlmMessage.text("user", "ping")])
            assert resp.content == "ok"
            clients_per_round.append(router._get_http_client(cfg.providers["vllm"]))

        asyncio.run(_call_without_closing_router())
        assert len(router._loop_clients) == 1
        asyncio.run(_call_without_closing_router())
        assert len(router._loop_clients) == 1
        assert clients_per_round[0].is_closed is True
        asyncio.run(_call_without_closing_router())
        assert len(router._loop_clients) == 1
        assert clients_per_round[1].is_closed is True
        asyncio.run(router.aclose())
        assert len(router._loop_clients) == 0
        assert clients_per_round[2].is_closed is True
    finally:
        httpd.shutdown()
        httpd.server_close()
        server_thread.join(timeout=2)


async def test_loop_isolated_reload_schedules_other_loop_and_aclose_handles_retired_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 reload 会向其他活跃循环安全投递关闭任务，且 aclose 能容错关闭已结束循环与异常退役客户端。"""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "model": "qwen3",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    real_async_client = httpx.AsyncClient

    def _mock_async_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client)

    cfg = LlmKitConfig(
        providers={
            "vllm": ProviderConfig(
                id="vllm",
                base_url="http://llm.local/v1",
                auth=AuthConfig(type="bearer", token="tok-1"),
            )
        },
        models={
            "vllm/qwen": ModelSpec(
                id="vllm/qwen",
                provider="vllm",
                model_name="qwen3",
                kind="chat",
                api="openai-completions",
            )
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="vllm/qwen")},
    )
    router = LlmRouter(cfg, options=RouterOptions(loop_isolated_clients=True))

    bg_loop = asyncio.new_event_loop()
    bg_ready = threading.Event()
    def _run_bg() -> None:
        asyncio.set_event_loop(bg_loop)
        bg_ready.set()
        bg_loop.run_forever()

    bg_thread = threading.Thread(target=_run_bg, daemon=True)
    bg_thread.start()
    assert bg_ready.wait(timeout=2)

    closed_loop = asyncio.new_event_loop()
    closed_client = real_async_client(transport=httpx.MockTransport(handler))
    closed_loop.close()
    router._loop_clients[closed_loop] = {"vllm": closed_client}

    try:
        fut = asyncio.run_coroutine_threadsafe(
            router.chat("chat.main").complete([LlmMessage.text("user", "from-bg")]),
            bg_loop,
        )
        assert fut.result(timeout=2).content == "ok"
        bg_client = router._loop_clients[bg_loop]["vllm"]
        assert not bg_client.is_closed

        # 替换 provider 触发 reload：应关闭 closed_client，并通过 call_soon_threadsafe 关闭 bg_client
        new_cfg = LlmKitConfig(
            providers={
                "vllm": ProviderConfig(
                    id="vllm",
                    base_url="http://llm.local/v2",
                    auth=AuthConfig(type="bearer", token="tok-2"),
                )
            },
            models=cfg.models,
            slots=cfg.slots,
        )
        await router.reload(new_cfg)
        assert closed_loop not in router._loop_clients
        assert closed_client.is_closed

        deadline = time.monotonic() + 2.0
        while not bg_client.is_closed and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert bg_client.is_closed

        class _BrokenRetiredClient:
            is_closed = False

            async def aclose(self) -> None:
                raise RuntimeError("cross-loop close boom")

        router._retired_clients[999999] = _BrokenRetiredClient()
        await router.aclose()
        assert router._retired_clients == {}
    finally:
        bg_loop.call_soon_threadsafe(bg_loop.stop)
        bg_thread.join(timeout=2)
        bg_loop.close()


async def test_stream_disable_retry_preserves_fallback_chain() -> None:
    """验证 stream(disable_retry=True) 仅关闭单模型传输重试，主模型失败后仍按链降级至备选模型。"""
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        calls.append(body["model"])
        if body["model"] == "primary-m":
            return httpx.Response(503, json={"error": "busy"})
        sse_body = (
            'data: {"choices":[{"delta":{"content":"fallback-ok"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse_body,
        )

    cfg = LlmKitConfig(
        providers={
            "vllm": ProviderConfig(
                id="vllm",
                base_url="http://llm.local/v1",
                auth=AuthConfig(type="bearer", token="tok"),
            )
        },
        models={
            "vllm/p": ModelSpec(
                id="vllm/p", provider="vllm", model_name="primary-m", kind="chat", api="openai-completions"
            ),
            "vllm/b": ModelSpec(
                id="vllm/b", provider="vllm", model_name="backup-m", kind="chat", api="openai-completions"
            ),
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="vllm/p", fallbacks=("vllm/b",))},
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        cfg,
        options=RouterOptions(
            http_client=client,
            retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.0, max_delay_seconds=0.0),
        ),
    )
    chunks = [
        ch
        async for ch in router.chat("chat.main").stream(
            [LlmMessage.text("user", "hi")],
            disable_retry=True,
        )
    ]
    assert calls == ["primary-m", "backup-m"]
    assert "".join(c.delta for c in chunks if c.kind == "content_delta") == "fallback-ok"
    await router.aclose()
    await client.aclose()


@contextlib.contextmanager
def _local_keepalive_server() -> Iterator[tuple[LlmKitConfig, ProviderConfig]]:
    """启动本地 HTTP/1.1 keep-alive 桩服务，返回对应配置与供应商对象。"""
    payload = json.dumps(
        {
            "id": "chatcmpl-ka",
            "model": "qwen3",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ka-ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    ).encode("utf-8")

    class _KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _KeepAliveHandler)
    port = httpd.server_address[1]
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()
    cfg = LlmKitConfig(
        providers={
            "vllm": ProviderConfig(
                id="vllm",
                base_url=f"http://127.0.0.1:{port}/v1",
                auth=AuthConfig(type="bearer", token="tok"),
            )
        },
        models={
            "vllm/qwen": ModelSpec(
                id="vllm/qwen",
                provider="vllm",
                model_name="qwen3",
                kind="chat",
                api="openai-completions",
            )
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="vllm/qwen")},
    )
    try:
        yield cfg, cfg.providers["vllm"]
    finally:
        httpd.shutdown()
        httpd.server_close()
        server_thread.join(timeout=2)


def test_aclose_current_loop_and_factory_zero_resource_warning_keepalive() -> None:
    """验证真实本地 keep-alive socket 跨 asyncio.run() 时，aclose_current_loop 与 factory 均零 ResourceWarning。"""
    with _local_keepalive_server() as (cfg, provider_vllm):
        # 1. loop_isolated_clients=True + 退出循环前显式调用 aclose_current_loop()
        router_iso = LlmRouter(cfg, options=RouterOptions(loop_isolated_clients=True))

        async def _round_iso() -> None:
            res = await router_iso.chat("chat.main").complete([LlmMessage.text("user", "hi")])
            assert res.content == "ka-ok"
            closed = await router_iso.aclose_current_loop()
            assert closed == 1

        gc.collect()
        with warnings.catch_warnings(record=True) as caught_iso:
            warnings.simplefilter("always", ResourceWarning)
            asyncio.run(_round_iso())
            asyncio.run(_round_iso())
            gc.collect()
        assert len(router_iso._loop_clients) == 0
        assert not [w for w in caught_iso if issubclass(w.category, ResourceWarning)]

        # 2. http_client_factory 短生命周期方案
        @contextlib.asynccontextmanager
        async def _factory(provider: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
            async with httpx.AsyncClient(timeout=provider.timeout_ms / 1000.0) as c:
                yield c

        router_fac = LlmRouter(cfg, options=RouterOptions(http_client_factory=_factory))

        async def _round_fac() -> None:
            res = await router_fac.chat("chat.main").complete([LlmMessage.text("user", "hi")])
            assert res.content == "ka-ok"

        with warnings.catch_warnings(record=True) as caught_fac:
            warnings.simplefilter("always", ResourceWarning)
            asyncio.run(_round_fac())
            asyncio.run(_round_fac())
            gc.collect()
        assert not [w for w in caught_fac if issubclass(w.category, ResourceWarning)]

        # 3. 覆盖 aclose_current_loop() 的无 running loop 兜底、在途转退役池以及顺带清理已关闭旧循环
        assert asyncio.run(router_fac.aclose_current_loop()) == 0

        router_inflight = LlmRouter(cfg, options=RouterOptions(loop_isolated_clients=True))

        async def _test_inflight_and_stale_cleanup() -> None:
            async with router_inflight._borrow_http_client(provider_vllm) as active_client:
                res = await router_inflight.chat("chat.main").complete([LlmMessage.text("user", "inflight")])
                assert res.content == "ka-ok"
                # 在途期间注入已关闭旧循环残留池，验证 aclose_current_loop 一并清理并返回 1
                stale_loop = asyncio.new_event_loop()
                stale_client = httpx.AsyncClient()
                stale_loop.close()
                router_inflight._loop_clients[stale_loop] = {"vllm": stale_client}
                # 当前循环客户端正在途时转入退役池（本次直接关闭 stale_client）
                closed_now = await router_inflight.aclose_current_loop()
                assert closed_now == 1
                assert stale_client.is_closed is True
                assert id(active_client) in router_inflight._retired_clients
                assert active_client.is_closed is False
            # 借用退出后退役客户端确定性关闭且移除
            assert id(active_client) not in router_inflight._retired_clients
            assert active_client.is_closed is True

        asyncio.run(_test_inflight_and_stale_cleanup())


def test_pooled_plain_and_early_closed_factory_keepalive() -> None:
    """验证工厂池化协同、普通 AsyncClient 工厂、提前关闭 ACM 退栈与无 running loop 兜底。"""
    with _local_keepalive_server() as (cfg, provider_vllm):
        # 4. RC2：http_client_factory 与 loop_isolated_clients=True 协同（同 loop 复用、切 loop 隔离）
        created_clients: list[httpx.AsyncClient] = []
        exited_count = 0

        @contextlib.asynccontextmanager
        async def _pooled_factory(provider: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
            nonlocal exited_count
            async with httpx.AsyncClient(timeout=provider.timeout_ms / 1000.0) as client:
                created_clients.append(client)
                yield client
            exited_count += 1

        router_pooled_fac = LlmRouter(
            cfg,
            options=RouterOptions(http_client_factory=_pooled_factory, loop_isolated_clients=True),
        )

        async def _round_pooled() -> tuple[int, int]:
            async with router_pooled_fac._borrow_http_client(provider_vllm) as c1:
                await router_pooled_fac.chat("chat.main").complete([LlmMessage.text("user", "p1")])
            async with router_pooled_fac._borrow_http_client(provider_vllm) as c2:
                await router_pooled_fac.chat("chat.main").complete([LlmMessage.text("user", "p2")])
            closed = await router_pooled_fac.aclose_current_loop()
            assert closed == 1
            return id(c1), id(c2)

        with warnings.catch_warnings(record=True) as caught_pooled:
            warnings.simplefilter("always", ResourceWarning)
            id1a, id1b = asyncio.run(_round_pooled())
            id2a, id2b = asyncio.run(_round_pooled())
            gc.collect()
        assert id1a == id1b
        assert id2a == id2b
        assert len(created_clients) == 2
        assert exited_count == 2
        assert all(c.is_closed for c in created_clients)
        assert not [w for w in caught_pooled if issubclass(w.category, ResourceWarning)]

        # 5. RC2：同时兼容直接返回 httpx.AsyncClient（非 ACM）的普通工厂
        plain_clients: list[httpx.AsyncClient] = []

        def _plain_factory(provider: ProviderConfig) -> httpx.AsyncClient:
            c = httpx.AsyncClient(timeout=provider.timeout_ms / 1000.0)
            plain_clients.append(c)
            return c

        router_plain_fac = LlmRouter(
            cfg,
            options=RouterOptions(http_client_factory=_plain_factory, loop_isolated_clients=False),
        )
        asyncio.run(router_plain_fac.chat("chat.main").complete([LlmMessage.text("user", "plain")]))
        assert len(plain_clients) == 1 and plain_clients[0].is_closed

        # 6. RC2 审查补强：客户端提前关闭后仍执行 ACM 退栈回调避免泄漏
        exited_early = 0

        @contextlib.asynccontextmanager
        async def _early_close_factory(provider: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
            nonlocal exited_early
            async with httpx.AsyncClient(timeout=provider.timeout_ms / 1000.0) as client:
                yield client
            exited_early += 1

        router_early = LlmRouter(
            cfg,
            options=RouterOptions(http_client_factory=_early_close_factory, loop_isolated_clients=True),
        )

        async def _test_early_closed_acm_exit() -> None:
            async with router_early._borrow_http_client(provider_vllm) as c:
                await c.aclose()
                assert c.is_closed is True
            closed_cnt = await router_early.aclose_current_loop()
            assert closed_cnt == 1

        asyncio.run(_test_early_closed_acm_exit())
        assert exited_early == 1
        assert len(router_early._client_exit_cbs) == 0

        # 显式验证无 running loop 时 aclose_current_loop 返回 0（在 asyncio.run 外手动驱动单步协程）
        coro = router_early.aclose_current_loop()
        try:
            coro.send(None)
        except StopIteration as stop:
            assert stop.value == 0


def test_llm_router_replaced_closed_client_and_cross_thread_acm_exit() -> None:
    """验证覆盖已关闭 existing 客户端及跨线程关闭时，均能正确退出 _client_exit_cbs ACM。"""
    import threading

    cfg = LlmKitConfig(
        providers={
            "p1": ProviderConfig(id="p1", base_url="https://api.example.com", auth=AuthConfig(type="none"))
        },
        models={
            "p1/m1": ModelSpec(
                id="p1/m1",
                provider="p1",
                model_name="m1",
                kind="chat",
                api="openai-completions",
            )
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p1/m1")},
    )
    provider = cfg.providers["p1"]
    exits = 0

    @contextlib.asynccontextmanager
    async def _factory(p: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
        nonlocal exits
        async with httpx.AsyncClient(timeout=p.timeout_ms / 1000.0) as c:
            yield c
        exits += 1

    # 1. 同一 loop 内提前关闭 existing 后再次借用，重建时必须退出旧 ACM
    router_replace = LlmRouter(cfg, options=RouterOptions(http_client_factory=_factory, loop_isolated_clients=True))

    async def _run_replace() -> None:
        async with router_replace._borrow_http_client(provider) as c1:
            await c1.aclose()
            assert c1.is_closed is True
        async with router_replace._borrow_http_client(provider) as c2:
            assert c2 is not c1 and not c2.is_closed
        await router_replace.aclose_current_loop()

    asyncio.run(_run_replace())
    assert exits == 2
    assert len(router_replace._client_exit_cbs) == 0

    # 2. 跨线程调度关闭已关闭但仍挂有 ACM 回调的客户端
    exits_xt = 0

    @contextlib.asynccontextmanager
    async def _factory_xt(p: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
        nonlocal exits_xt
        async with httpx.AsyncClient(timeout=p.timeout_ms / 1000.0) as c:
            yield c
        exits_xt += 1

    router_xt = LlmRouter(cfg, options=RouterOptions(http_client_factory=_factory_xt, loop_isolated_clients=True))
    ready = threading.Event()
    done = threading.Event()
    bg_loop: asyncio.AbstractEventLoop | None = None
    bg_client: httpx.AsyncClient | None = None

    def _bg_loop() -> None:
        async def _inner() -> None:
            nonlocal bg_loop, bg_client
            loop = asyncio.get_running_loop()
            async with router_xt._borrow_http_client(provider) as c:
                await c.aclose()
                bg_client = c
                bg_loop = loop
            ready.set()
            while not done.is_set():
                await asyncio.sleep(0.01)

        asyncio.run(_inner())

    th = threading.Thread(target=_bg_loop, daemon=True)
    th.start()
    assert ready.wait(timeout=3)
    assert bg_loop is not None and bg_client is not None
    scheduled = router_xt._schedule_loop_close(bg_loop, bg_client)
    assert scheduled is True
    for _ in range(50):
        if exits_xt == 1:
            break
        threading.Event().wait(0.02)
    done.set()
    th.join(timeout=3)
    assert exits_xt == 1
