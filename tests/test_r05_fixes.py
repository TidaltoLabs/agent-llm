"""R05 盲审全部 P1/P2 修复专项回归单元测试。"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from tidaltolabs.agent_llm import (
    AuthConfig,
    ChatStructuredDecisionAdapter,
    DecisionQuestion,
    HandoffPolicy,
    JudgmentInput,
    JudgmentSpec,
    LlmContentBlock,
    LlmError,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RetryPolicy,
    RouterOptions,
    SlotBinding,
    WireApiRegistry,
    build_judgment_messages,
    build_window_probe_messages,
    decide_via_chat_client,
    probe_context_window,
    run_judgment,
    to_anthropic_messages,
    to_openai_completions_messages,
    to_openai_responses_input,
)


def _four_api_config() -> LlmKitConfig:
    return LlmKitConfig(
        providers={
            "p": ProviderConfig(
                id="p",
                base_url="http://api.local/v1",
                auth=AuthConfig(type="bearer", token="tok"),
            )
        },
        models={
            "p/oai": ModelSpec(
                id="p/oai", provider="p", model_name="deepseek-chat", kind="chat", api="openai-completions"
            ),
            "p/resp": ModelSpec(
                id="p/resp", provider="p", model_name="gpt-5", kind="chat", api="openai-responses"
            ),
            "p/anth": ModelSpec(
                id="p/anth", provider="p", model_name="claude-3-7-sonnet", kind="chat", api="anthropic-messages"
            ),
            "p/gem": ModelSpec(
                id="p/gem", provider="p", model_name="gemini-2.5-flash", kind="chat", api="google-genai"
            ),
            "p/emb": ModelSpec(
                id="p/emb", provider="p", model_name="text-emb-3", kind="embedding", api="openai-embeddings"
            ),
        },
        slots={
            "chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/oai"),
            "embedding.default": SlotBinding(slot="embedding.default", kind="embedding", primary="p/emb"),
        },
    )


def test_handoff_policy_for_locale_and_validation() -> None:
    """验证 HandoffPolicy.for_locale 支持 en/zh 且非法值抛 ValueError。"""
    en = HandoffPolicy.for_locale("en")
    zh = HandoffPolicy.for_locale("zh")
    assert en.empty_message_placeholder == "(empty)"
    assert zh.empty_message_placeholder == "(空)"
    assert zh.modality_labels["image"] == "图片"
    with pytest.raises(ValueError, match="locale"):
        HandoffPolicy.for_locale("fr")  # type: ignore[arg-type]


async def test_router_handoff_policy_propagates_to_all_four_chat_adapters() -> None:
    """验证 RouterOptions.handoff_policy 贯通至全部 4 个内置 Chat 适配器且不污染外部 WireApiRegistry。"""
    seen_bodies: dict[str, dict[str, Any]] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if req.url.path == "/v1/chat/completions":
            seen_bodies["openai-completions"] = body
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]})
        if req.url.path == "/v1/responses":
            seen_bodies["openai-responses"] = body
            return httpx.Response(200, json={"status": "completed", "output": []})
        if req.url.path == "/v1/messages":
            seen_bodies["anthropic-messages"] = body
            return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]})
        if "generateContent" in req.url.path:
            seen_bodies["google-genai"] = body
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})
        return httpx.Response(404)

    zh_policy = HandoffPolicy.for_locale("zh")
    shared_registry = WireApiRegistry()
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        _four_api_config(),
        options=RouterOptions(
            http_client=http,
            wire_registry=shared_registry,
            handoff_policy=zh_policy,
        ),
    )
    # 确认外部共享注册表适配器未被原地污染
    assert getattr(shared_registry.get_chat("openai-completions"), "_handoff_policy", None) is None

    audio_msg = [
        LlmMessage(
            role="user",
            blocks=(LlmContentBlock(type="audio", base64="AA==", audio_format="wav", filename="a.wav"),),
        )
    ]
    artifact_msg = [
        LlmMessage(
            role="user",
            blocks=(LlmContentBlock(type="artifact_ref", title="报告", task_type="report"),),
        )
    ]
    await router.chat_by_model("p/oai").complete(artifact_msg)
    await router.chat_by_model("p/resp").complete(audio_msg)
    await router.chat_by_model("p/anth").complete(audio_msg)
    await router.chat_by_model("p/gem").complete(artifact_msg)

    assert "产物引用：报告" in json.dumps(seen_bodies["openai-completions"], ensure_ascii=False)
    assert "音频" in json.dumps(seen_bodies["openai-responses"], ensure_ascii=False)
    assert "音频" in json.dumps(seen_bodies["anthropic-messages"], ensure_ascii=False)
    assert "产物引用：报告" in json.dumps(seen_bodies["google-genai"], ensure_ascii=False)

    # explain_model 与 assemble_chat_request 也默认继承 router._handoff_policy
    explained = router.explain_model("p/oai")
    assert explained["api"] == "openai-completions"
    assembled = router.assemble_chat_request("p/anth", [LlmMessage(role="user", blocks=())], stream=False)
    assert assembled.body["messages"][0]["content"][0]["type"] == "text"
    assert assembled.body["messages"][0]["content"][0]["text"] == "(空)"

    await router.aclose()
    await http.aclose()


async def test_probe_strict_locale_validation() -> None:
    """验证 probe.py 严格拒绝非法 locale（如 zh-CN / ja / 空串）。"""
    for bad in ("zh-CN", "ja", ""):
        with pytest.raises(ValueError, match="locale"):
            build_window_probe_messages(100, "H1", "M1", locale=bad)  # type: ignore[arg-type]

    router = LlmRouter(_four_api_config())
    with pytest.raises(ValueError, match="locale"):
        await probe_context_window(router, sizes=(), locale="zh-CN")  # type: ignore[arg-type]
    await router.aclose()


async def test_chat_decision_safe_template_and_router_closed_passthrough() -> None:
    """验证 prompt_template 含 JSON {} 不炸 KeyError 且防二次替换，并放行 ROUTER_CLOSED。"""
    template = '示例格式: {"choice": "a", "foo": "{bar}"}\n状态={state}\n问题={questions}'
    rendered = ChatStructuredDecisionAdapter._build_prompt(
        '含占位符{questions}',
        {"q1": DecisionQuestion(type="choice", instructions="选择", criteria={"a": "A"})},
        prompt_template=template,
    )
    assert '{"choice": "a", "foo": "{bar}"}' in rendered
    assert "状态=含占位符{questions}" in rendered
    assert "问题={" in rendered

    class _ClosedChatClient:
        async def complete(self, *args: Any, **kwargs: Any) -> Any:
            _ = (args, kwargs)
            raise LlmError("ROUTER_CLOSED", "路由器已关闭", status_code=503)

    with pytest.raises(LlmError) as exc_info:
        await decide_via_chat_client(
            _ClosedChatClient(),
            state={"x": 1},
            questions={"q1": DecisionQuestion(type="noul", instructions="判定")},
        )
    assert exc_info.value.error_code == "ROUTER_CLOSED"

    # router_resolver 抛出 ROUTER_CLOSED 时同样应显式重抛而非吞为 DECISION_CHAT_FALLBACK_FAILED
    def _closed_resolver(_target: str) -> Any:
        raise LlmError("ROUTER_CLOSED", "路由器已关闭", status_code=503)

    adapter = ChatStructuredDecisionAdapter()
    bridge_model = ModelSpec(
        id="p/bridge",
        provider="p",
        model_name="bridge",
        kind="decision",
        api="chat-structured-decision",
        compat={"target_chat_model": "p/oai"},
    )
    with pytest.raises(LlmError) as exc_info2:
        await adapter.decide(
            model=bridge_model,
            state={"x": 1},
            questions={"q1": DecisionQuestion(type="noul", instructions="判定")},
            router_resolver=_closed_resolver,
        )
    assert exc_info2.value.error_code == "ROUTER_CLOSED"


def test_handoff_three_silent_drop_fixes() -> None:
    """验证 handoff.py 3 处静默丢块修复。"""
    policy = HandoffPolicy.for_locale("zh")

    # 1. to_openai_completions_messages: flatten_text_content_list=True 且含多模态时不再丢块
    img_msg = LlmMessage(
        role="user",
        blocks=(
            LlmContentBlock(type="text", text="看图"),
            LlmContentBlock(type="image", url="https://example.com/1.png"),
        ),
    )
    oai = to_openai_completions_messages([img_msg], flatten_text_content_list=True, handoff_policy=policy)
    assert isinstance(oai[0]["content"], list)
    assert any(p["type"] == "image_url" for p in oai[0]["content"])
    assert any(p["type"] == "text" and p["text"] == "看图" for p in oai[0]["content"])

    # 2. to_openai_responses_input: audio、非 user 媒体块、无 tool_result 的 role="tool" 不再静默丢弃
    resp_msgs = [
        LlmMessage(
            role="user",
            blocks=(LlmContentBlock(type="audio", base64="AA==", filename="v.wav"),),
        ),
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="image", url="https://example.com/a.png", filename="a.png"),),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="text", text="纯文本工具返回"),),
        ),
        LlmMessage(role="tool", blocks=()),
    ]
    _, items = to_openai_responses_input(resp_msgs, handoff_policy=policy)
    assert len(items) == 4
    assert "音频" in items[0]["content"][0]["text"]
    assert "图片" in items[1]["content"][0]["text"]
    assert items[2]["content"][0]["text"] == "纯文本工具返回"
    assert items[3]["content"][0]["text"] == "(空)"

    # 3. to_anthropic_messages: 空 user 兜底 empty_message_placeholder，audio 降级文本，无 tool_result 或混合块不丢
    anth_msgs = [
        LlmMessage(role="user", blocks=()),
        LlmMessage(role="assistant", blocks=(LlmContentBlock(type="text", text="hi"),)),
        LlmMessage(
            role="user",
            blocks=(LlmContentBlock(type="audio", base64="AA==", filename="s.wav"),),
        ),
        LlmMessage(
            role="tool",
            blocks=(
                LlmContentBlock(type="tool_result", call_id="c1", content="ok"),
                LlmContentBlock(type="text", text="附带说明"),
            ),
        ),
        LlmMessage(role="tool", blocks=()),
    ]
    _, out_anth = to_anthropic_messages(anth_msgs, handoff_policy=policy)
    assert out_anth[0] == {"role": "user", "content": [{"type": "text", "text": "(空)"}]}
    assert "音频" in out_anth[2]["content"][0]["text"]
    assert any(b.get("type") == "tool_result" for b in out_anth[2]["content"])
    assert any(b.get("text") == "附带说明" for b in out_anth[2]["content"])
    assert any(b.get("text") == "(空)" for b in out_anth[2]["content"])

    # 4. to_openai_responses_input: 同一 role="tool" 混合 tool_result 与 text/image 时不丢 fallback_parts
    mixed_resp = [
        LlmMessage(
            role="tool",
            blocks=(
                LlmContentBlock(type="tool_result", call_id="c1", content="res"),
                LlmContentBlock(type="text", text="附加文本"),
                LlmContentBlock(type="image", url="https://example.com/t.png", filename="t.png"),
            ),
        )
    ]
    _, mixed_items = to_openai_responses_input(mixed_resp, handoff_policy=policy)
    assert mixed_items[0]["type"] == "function_call_output"
    assert "附加文本" in mixed_items[1]["content"][0]["text"]
    assert "图片" in mixed_items[1]["content"][0]["text"]


async def test_embedding_disable_retry_and_judgment_custom_texts() -> None:
    """验证 RoutedEmbeddingClient.embed(disable_retry=True) 及 JudgmentSpec 自定义英文/中文默认提示与反馈。"""
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, json={"error": "busy"})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        _four_api_config(),
        options=RouterOptions(
            http_client=http,
            retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.0, max_delay_seconds=0.0),
        ),
    )
    with pytest.raises(LlmError):
        await router.embedding("embedding.default").embed(["hello"], disable_retry=True)
    assert calls == 1

    calls = 0
    with pytest.raises(LlmError):
        await router.embedding("embedding.default").embed(["hello"], disable_retry=False)
    assert calls == 3
    await router.aclose()
    await http.aclose()

    # build_judgment_messages 默认不变 & 自定义生效
    default_msgs = build_judgment_messages("规则", [], "")
    assert "Please output" in default_msgs[1].plain_text()
    custom_msgs = build_judgment_messages("规则", [], "", default_directive="请直接输出结论")
    assert custom_msgs[1].plain_text() == "请直接输出结论"

    # run_judgment 传递 default_directive 与 malformed_args_feedback
    seen_feedbacks: list[Any] = []
    seen_directives: list[str] = []
    attempt_no = 0

    def j_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempt_no
        attempt_no += 1
        body = json.loads(req.content.decode("utf-8"))
        seen_directives.append(body["messages"][1]["content"])
        args = "{broken" if attempt_no == 1 else '{"ok": true}'
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"t{attempt_no}",
                                    "type": "function",
                                    "function": {"name": "emit", "arguments": args},
                                }
                            ],
                        },
                    }
                ]
            },
        )

    http_j = httpx.AsyncClient(transport=httpx.MockTransport(j_handler))
    r_j = LlmRouter(_four_api_config(), options=RouterOptions(http_client=http_j))
    spec = JudgmentSpec(
        name="custom_text_test",
        output="tool",
        max_attempts=2,
        failure_policy="fail_closed",
        max_tokens=128,
        output_tool=[{"type": "function", "function": {"name": "emit", "parameters": {"type": "object"}}}],
        default_directive="请直接调用工具提交",
        malformed_args_feedback="参数不是合法 JSON，请重传",
    )

    def _make_input(_attempt: int, feedback: Any) -> JudgmentInput:
        seen_feedbacks.append(feedback)
        return JudgmentInput(instruction="说明", directive="")

    res = await run_judgment(spec, _make_input, router=r_j)
    assert res.outcome == "ok" and res.value == {"ok": True}
    assert seen_directives == ["请直接调用工具提交", "请直接调用工具提交"]
    assert seen_feedbacks == [None, "参数不是合法 JSON，请重传"]
    await r_j.aclose()
    await http_j.aclose()
