"""Decision (System 1) 协议适配器单元测试：systemone、chat-structured-decision 与 noop。"""

from __future__ import annotations

import asyncio
import json

import httpx

from tidaltolabs.agent_llm import (
    AuthConfig,
    ChatOptions,
    ChatResponse,
    ChatStructuredDecisionAdapter,
    DecisionQuestion,
    LlmError,
    LlmKitConfig,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
    TokenUsage,
    decide_via_chat_client,
)
from tidaltolabs.agent_llm.adapters.systemone import register_systemone_adapter


async def test_systemone_batching_optional_diagnostics_and_fail_open() -> None:
    """验证通用 systemone 协议的三题型解析、超上限自动分批、无诊断字段兼容与故障降级。"""
    batches_seen: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/systemone"
        assert req.headers.get("x-api-key") == "sys-key"
        body = json.loads(req.content.decode("utf-8"))
        qs = body["questions"]
        batches_seen.append(len(qs))

        answers: dict[str, object] = {}
        for k, q in qs.items():
            if q["type"] == "choice":
                answers[k] = {
                    "choice": "ops",
                    "confidence": 0.94,
                    "probabilities": {"ops": 0.94, "billing": 0.06},
                    # 模拟带诊断字段的端点
                    "diagnostics": {"label_mass": 0.96, "argmax_is_label": True},
                }
            elif q["type"] == "noul":
                # 模拟不返回 diagnostics 字段的第三方 System One 端点
                answers[k] = {"noul": 0.88, "confidence": 0.88}
            else:
                answers[k] = {
                    "score": 2.0,
                    "confidence": 0.91,
                    "legend": {"0": "低", "1": "中", "2": "高"},
                }
        return httpx.Response(200, json={"answers": answers, "usage": {"input_tokens": 42}})

    cfg = LlmKitConfig(
        providers={
            "dec": ProviderConfig(
                id="dec",
                base_url="http://decision.local",
                auth=AuthConfig(type="header", header_name="x-api-key", token="sys-key"),
            )
        },
        models={
            "dec/sys1": ModelSpec(
                id="dec/sys1",
                provider="dec",
                model_name="systemone",
                kind="decision",
                api="systemone",
                compat={"max_questions": 2},
            )
        },
        slots={
            "decision.default": SlotBinding(
                slot="decision.default",
                kind="decision",
                primary="dec/sys1",
                fail_open=True,
            )
        },
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))
    register_systemone_adapter(router)

    dec_client = router.decision("decision.default")
    assert dec_client.is_ready is True

    questions = {
        "q1": DecisionQuestion(type="choice", instructions="分类", criteria={"ops": "运维", "billing": "账单"}),
        "q2": DecisionQuestion(type="noul", instructions="是否紧急"),
        "q3": DecisionQuestion(type="score", instructions="严重程度", criteria=["低", "中", "高"]),
    }
    res = await dec_client.decide({"msg": "生产节点告警"}, questions)
    assert res.ok is True
    assert batches_seen == [2, 1]
    a1 = res.get("q1")
    a2 = res.get("q2")
    a3 = res.get("q3")
    assert a1 is not None and a1.choice == "ops"
    assert a1.diagnostics.diagnostics_available is True
    assert a2 is not None and a2.noul == 0.88
    assert a2.diagnostics.diagnostics_available is False
    assert a2.diagnostics.healthy is True
    assert a3 is not None and a3.score == 2.0
    await client.aclose()


async def test_systemone_fallback_to_chat_and_noop() -> None:
    """验证主 systemone 故障时自动降级到 chat-structured-decision 协议。"""
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/systemone":
            return httpx.Response(503, json={"error": "down"})
        if req.url.path.endswith("/chat/completions"):
            payload = {
                "is_urgent": {"noul": 0.92, "confidence": 0.92},
                "route": {"choice": "report", "confidence": 0.89},
            }
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
                },
            )
        return httpx.Response(404)

    cfg = LlmKitConfig(
        providers={
            "dec": ProviderConfig(id="dec", base_url="http://dec.local"),
            "chatp": ProviderConfig(id="chatp", base_url="http://chat.local/v1"),
        },
        models={
            "dec/primary": ModelSpec(
                id="dec/primary",
                provider="dec",
                model_name="systemone",
                kind="decision",
                api="systemone",
            ),
            "chatp/fast": ModelSpec(
                id="chatp/fast",
                provider="chatp",
                model_name="fast-chat",
                kind="chat",
                api="openai-completions",
            ),
            "dec/chat-fb": ModelSpec(
                id="dec/chat-fb",
                provider="chatp",
                model_name="fast-chat",
                kind="decision",
                api="chat-structured-decision",
                compat={"target_chat_model": "chatp/fast", "enable_thinking": False},
            ),
            "dec/noop": ModelSpec(id="dec/noop", provider="dec", model_name="noop", kind="decision", api="noop"),
        },
        slots={
            "decision.guard": SlotBinding(
                slot="decision.guard",
                kind="decision",
                primary="dec/primary",
                fallbacks=("dec/chat-fb",),
                fail_open=True,
            ),
            "decision.off": SlotBinding(slot="decision.off", kind="decision", primary="dec/noop", fail_open=True),
        },
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))
    register_systemone_adapter(router)

    res = await router.decision("decision.guard").decide(
        "给我出一份本月运行专项报告",
        {
            "is_urgent": DecisionQuestion(type="noul", instructions="是否紧急"),
            "route": DecisionQuestion(type="choice", instructions="路由", criteria={"chat": "对话", "report": "报告"}),
        },
    )
    assert res.ok is True
    assert res.native_probability is False
    route_ans = res.get("route")
    assert route_ans is not None and route_ans.choice == "report"

    # 测试 noop 与未配置槽位
    assert router.decision("decision.off").is_ready is False
    noop_res = await router.decision("decision.off").decide("x", {"a": DecisionQuestion(type="noul", instructions="?")})
    assert noop_res.ok is False and noop_res.error_code == "DECISION_NOOP"

    missing_res = await router.decision("decision.missing").decide("x", {})
    assert missing_res.ok is False and missing_res.error_code == "DECISION_SLOT_UNCONFIGURED"
    await client.aclose()


async def test_systemone_top_level_diagnostics_model_field_and_http_errors() -> None:
    """验证请求体携带 model、顶层 diagnostics 解析、require_diagnostics 严检及 HTTP 精确错误码。"""
    seen_bodies: list[dict[str, object]] = []
    mode_holder = {"mode": "ok"}

    def handler(req: httpx.Request) -> httpx.Response:
        if mode_holder["mode"] == "401":
            return httpx.Response(401, json={"error": "bad key"})
        if mode_holder["mode"] == "400":
            return httpx.Response(400, json={"error": "bad request"})
        if mode_holder["mode"] == "404":
            return httpx.Response(404)
        if mode_holder["mode"] == "empty":
            return httpx.Response(200, json={"answers": {"other_q": {"noul": 0.5}}})
        body = json.loads(req.content.decode("utf-8"))
        seen_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "model": "d3-live",
                "answers": {
                    "q_ok": {"type": "choice", "choice": "in_scope", "confidence": 0.96},
                    "q_no_diag": {"type": "noul", "noul": 0.85, "confidence": 0.85},
                },
                "diagnostics": {
                    "q_ok": {"label_mass": 0.97, "argmax_is_label": True},
                },
                "usage": {"input_tokens": 55},
            },
        )

    cfg = LlmKitConfig(
        providers={
            "dec": ProviderConfig(
                id="dec",
                base_url="http://decision.local",
                auth=AuthConfig(type="header", header_name="x-api-key", token="d3-key"),
            )
        },
        models={
            "dec/d3": ModelSpec(
                id="dec/d3",
                provider="dec",
                model_name="d3",
                kind="decision",
                api="systemone",
                compat={"require_diagnostics": True, "default_min_label_mass": 0.90},
            )
        },
        slots={
            "decision.strict": SlotBinding(
                slot="decision.strict",
                kind="decision",
                primary="dec/d3",
                fail_open=True,
            )
        },
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))
    register_systemone_adapter(router)
    dec = router.decision("decision.strict")

    res = await dec.decide(
        {"current_message": "你好"},
        {
            "q_ok": DecisionQuestion(type="choice", instructions="判断范围", criteria={"in_scope": "是"}),
            "q_no_diag": DecisionQuestion(type="noul", instructions="是否注入"),
        },
        timeout_sec=2.0,
    )
    assert res.ok is True
    assert res.model == "d3-live"
    assert res.input_tokens == 55
    assert seen_bodies[0]["model"] == "d3"

    ans_ok = res.get("q_ok")
    assert ans_ok is not None and ans_ok.diagnostics.healthy is True and ans_ok.uncertain is False
    ans_no_diag = res.get("q_no_diag")
    assert ans_no_diag is not None and ans_no_diag.diagnostics.healthy is False and ans_no_diag.uncertain is True

    for status_str, expected_code in [
        ("401", "DECISION_UNAUTHORIZED"),
        ("400", "DECISION_BAD_REQUEST"),
        ("404", "DECISION_NOT_FOUND"),
        ("empty", "DECISION_INVALID_RESPONSE"),
    ]:
        mode_holder["mode"] = status_str
        err_res = await dec.decide("s", {"q_ok": DecisionQuestion(type="noul", instructions="?")})
        assert err_res.ok is False and err_res.error_code == expected_code

    await client.aclose()


async def test_chat_decision_optional_client_and_decide_via_chat_client() -> None:
    """验证 ChatStructuredDecisionAdapter 允许 client/provider 为 None，且 decide_via_chat_client 可独立工作。"""
    seen_disable_retry: list[bool] = []

    class _FakeChatClient:
        async def complete(
            self,
            messages: object,
            *,
            options: ChatOptions | None = None,
            disable_retry: bool = False,
        ) -> ChatResponse:
            _ = (messages, options)
            seen_disable_retry.append(disable_retry)
            return ChatResponse(
                content='{"q1": {"choice": "yes", "confidence": 0.91}}',
                model="fake-chat",
                usage=TokenUsage(prompt_tokens=12, completion_tokens=8, total_tokens=20),
            )

    questions = {"q1": DecisionQuestion(type="choice", instructions="判断", criteria={"yes": "是", "no": "否"})}

    adapter = ChatStructuredDecisionAdapter()
    res1 = await adapter.decide(
        client=None,
        provider=None,
        model=ModelSpec(
            id="bridge",
            provider="noop",
            model_name="bridge",
            kind="decision",
            api="chat-structured-decision",
            compat={"target_chat_model": "fake-chat"},
        ),
        state={"msg": "hello"},
        questions=questions,
        router_resolver=lambda _target: _FakeChatClient(),
    )
    assert res1.ok is True and res1.get("q1") is not None and res1.get("q1").choice == "yes"  # type: ignore[union-attr]

    res2 = await decide_via_chat_client(
        _FakeChatClient(),
        state="direct",
        questions=questions,
        model_name="fake-chat",
    )
    assert res2.ok is True and res2.get("q1") is not None and res2.get("q1").choice == "yes"  # type: ignore[union-attr]
    assert seen_disable_retry == [True, True]


async def test_decide_via_chat_client_error_code_mapping() -> None:
    """验证 decide_via_chat_client 对超时与底层异常的精确错误码映射。"""
    questions = {"q1": DecisionQuestion(type="noul", instructions="判断")}

    class _RaiseClient:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        async def complete(self, _messages: object, *, options: ChatOptions | None = None) -> ChatResponse:
            _ = options
            raise self._exc

    r_timeout = await decide_via_chat_client(_RaiseClient(asyncio.TimeoutError()), state="x", questions=questions)
    assert r_timeout.ok is False and r_timeout.error_code == "DECISION_TIMEOUT"

    r_llm_timeout = await decide_via_chat_client(
        _RaiseClient(LlmError("LLM_TIMEOUT", "请求超时")),
        state="x",
        questions=questions,
    )
    assert r_llm_timeout.ok is False and r_llm_timeout.error_code == "DECISION_TIMEOUT"

    r_llm_err = await decide_via_chat_client(
        _RaiseClient(LlmError("LLM_UPSTREAM_5XX", "上游异常")),
        state="x",
        questions=questions,
    )
    assert r_llm_err.ok is False and r_llm_err.error_code == "DECISION_CHAT_FALLBACK_FAILED"

    r_generic_err = await decide_via_chat_client(
        _RaiseClient(RuntimeError("boom")),
        state="x",
        questions=questions,
    )
    assert r_generic_err.ok is False and r_generic_err.error_code == "DECISION_CHAT_FALLBACK_FAILED"
