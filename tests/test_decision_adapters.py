"""Decision (System 1) 协议适配器单元测试：systemone、chat-structured-decision 与 noop。"""

from __future__ import annotations

import json

import httpx

from tidaltolabs.agent_llm import (
    AuthConfig,
    DecisionQuestion,
    LlmKitConfig,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    SlotBinding,
)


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
    router = LlmRouter(cfg, http_client=client)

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
    router = LlmRouter(cfg, http_client=client)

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
