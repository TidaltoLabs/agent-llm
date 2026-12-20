"""模型能力表、跨模型切换、多模态投影与适配器对齐单元测试。"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from tidaltolabs.agent_llm import (
    DEFAULT_CONTEXT_WINDOW,
    ChatOptions,
    LlmContentBlock,
    LlmError,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelCapability,
    ModelCapabilityRegistry,
    ModelNotFoundError,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
    capability_for,
    coerce_llm_message,
    context_window_for,
    has_window_row,
    is_malformed_tool_args,
    prepare_handoff_messages,
    strip_thinking_keys,
    thinking_extra_body,
    to_anthropic_messages,
    to_google_genai_contents,
    to_openai_completions_messages,
    to_openai_responses_input,
)


def test_capability_registry_resolution_and_overrides() -> None:
    """验证能力表按精确行 > 长前缀 > 短前缀 > 保守默认值解析。"""
    assert context_window_for(" DeepSeek-Chat ") == 128_000
    assert context_window_for("qwen3.8-27b-custom") == DEFAULT_CONTEXT_WINDOW
    assert has_window_row("deepseek-chat") is True
    assert has_window_row("unknown-model-x") is False

    qwen_cap = capability_for("Qwen3-VL-72B")
    assert qwen_cap.thinking_toggle == "qwen_chat_template"
    assert "image" in qwen_cap.input_modalities

    ds_cap = capability_for("deepseek-reasoner")
    assert ds_cap.thinking_toggle == "deepseek_thinking"
    assert ds_cap.reasoning_fallback_into_content is True
    assert "answer_in_reasoning" in ds_cap.known_defects

    assert thinking_extra_body("deepseek-v3", False) == {"thinking": {"type": "disabled"}}
    assert thinking_extra_body("qwen3-32b", True) == {"chat_template_kwargs": {"enable_thinking": True}}
    assert thinking_extra_body("llama-3.3-70b", False) == {}

    cleaned = strip_thinking_keys({"thinking": {"type": "enabled"}, "top_k": 10}, source="test")
    assert cleaned == {"top_k": 10}

    reg = ModelCapabilityRegistry().with_overrides(
        [
            ModelCapability(
                match="qwen3.8-27b",
                kind="exact",
                context_window=262_144,
                window_source="measured",
                reasoning_fallback_into_content=True,
                known_defects=("param_name_as_function_name",),
            )
        ]
    )
    resolved = reg.resolve("QWEN3.8-27B")
    assert resolved.context_window == 262_144
    assert resolved.window_source == "measured"
    assert resolved.reasoning_fallback_into_content is True
    assert resolved.thinking_toggle == "qwen_chat_template"


def test_multimodal_handoff_and_cross_provider_transform() -> None:
    """验证跨模型思考保护、call_id 规范化、多模态投影与不支持模态降级策略。"""
    history = [
        LlmMessage(
            role="user",
            blocks=(
                LlmContentBlock(type="text", text="看图与文档"),
                LlmContentBlock(type="image", url="https://example.com/a.png"),
                LlmContentBlock(type="file", base64="JVBERg==", mime_type="application/pdf", filename="spec.pdf"),
                LlmContentBlock(type="audio", base64="UklGRg==", audio_format="wav", mime_type="audio/wav"),
            ),
        ),
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="thinking", thinking="异构思考", signature="foreign_sig"),
                LlmContentBlock(type="tool_call", call_id="call:weird/id#1", name="search", arguments={"q": "hi"}),
            ),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="call:weird/id#1", name="search", content="ok"),),
        ),
    ]

    # 切到纯文本模型：thinking 被安全剥离，不支持模态降级为文本，call_id 统一规范化
    transformed = prepare_handoff_messages(
        history,
        source_model="claude-sonnet-4-5",
        target_model="deepseek-chat",
        target_api="openai-completions",
    )
    user_texts = [b.text for b in transformed[0].blocks if b.type == "text"]
    assert any("unsupported by current model" in t for t in user_texts)
    assert all(b.type != "thinking" for b in transformed[1].blocks)
    tc_id = next(b.call_id for b in transformed[1].blocks if b.type == "tool_call")
    tr_id = next(b.call_id for b in transformed[2].blocks if b.type == "tool_result")
    assert tc_id == tr_id and tc_id.startswith("tc_")

    # raise 策略
    with pytest.raises(LlmError) as exc:
        prepare_handoff_messages(
            history,
            target_model="deepseek-chat",
            unsupported_modality_policy="raise",
        )
    assert exc.value.error_code == "UNSUPPORTED_MODALITY"

    # 四大协议多模态投影
    oai = to_openai_completions_messages(history)
    assert isinstance(oai[0]["content"], list)
    types_oai = {p["type"] for p in oai[0]["content"]}
    assert {"text", "image_url", "file", "input_audio"} <= types_oai

    _, resp_items = to_openai_responses_input(history)
    resp_types = {p["type"] for p in resp_items[0]["content"]}
    assert {"input_text", "input_image", "input_file"} <= resp_types

    _, anth_msgs = to_anthropic_messages(history)
    anth_types = {p["type"] for p in anth_msgs[0]["content"]}
    assert {"text", "image", "document"} <= anth_types

    _, gem_contents = to_google_genai_contents(history)
    assert any("fileData" in p or "inlineData" in p for p in gem_contents[0]["parts"])

    # OpenAI list content coerce 往返
    coerced = coerce_llm_message({"role": "user", "content": oai[0]["content"]})
    assert {b.type for b in coerced.blocks} == {"text", "image", "file", "audio"}
    assert is_malformed_tool_args({"_raw": "{bad"}) is True
    assert is_malformed_tool_args({"ok": 1}) is False


async def test_openai_capability_auto_toggle_strip_and_reasoning_fallback() -> None:
    """验证 OpenAiCompletionsAdapter 自动推导 DeepSeek 开关、剔除冲突键与受控推理兜底。"""
    captured_bodies: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "",
                            "reasoning_content": "这是写入推理字段的最终结论",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="https://api.local/v1")},
        models={
            "p/ds": ModelSpec(
                id="p/ds",
                provider="p",
                model_name="deepseek-reasoner",
                kind="chat",
                api="openai-completions",
            ),
            "p/qwen": ModelSpec(
                id="p/qwen",
                provider="p",
                model_name="qwen3-32b",
                kind="chat",
                api="openai-completions",
            ),
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/ds")},
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))

    resp = await router.chat("chat.main").complete(
        [LlmMessage.text("user", "hi")],
        options=ChatOptions(
            enable_thinking=False,
            extra_params={"chat_template_kwargs": {"enable_thinking": True}, "seed": 42},
        ),
    )
    # DeepSeek 自动使用 thinking.type=disabled，并剔除冲突的 chat_template_kwargs，保留 seed
    assert captured_bodies[0]["thinking"] == {"type": "disabled"}
    assert "chat_template_kwargs" not in captured_bodies[0]
    assert captured_bodies[0]["seed"] == 42
    # DeepSeek 启用了推理兜底
    assert resp.content == "这是写入推理字段的最终结论"

    # 切换到 Qwen（默认不启用推理兜底）
    router.switch_slot("chat.main", "p/qwen")
    resp_q = await router.chat("chat.main").complete(
        [LlmMessage.text("user", "hi")],
        options=ChatOptions(enable_thinking=False),
    )
    assert captured_bodies[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert resp_q.content == ""
    await client.aclose()


async def test_router_switching_override_isolation_and_gemini_thoughts() -> None:
    """验证 switch_slot / override_slot 并发隔离、list_models 与 Gemini thought 分块。"""
    seen_models: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if ":generateContent" in req.url.path:
            body = json.loads(req.content.decode("utf-8"))
            assert body["generationConfig"]["thinkingConfig"]["thinkingBudget"] == 2048
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "先推演", "thought": True},
                                    {"text": "再回答"},
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ],
                },
            )
        if req.url.path.endswith("/rerank"):
            return httpx.Response(
                200,
                json={"data": [{"index": 1, "score": 0.9}, {"index": 0, "score": 0.2}]},
            )
        body = json.loads(req.content.decode("utf-8"))
        seen_models.append(str(body["model"]))
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": body["model"]}}]},
        )

    cfg = LlmKitConfig(
        providers={
            "p": ProviderConfig(id="p", base_url="https://api.local/v1"),
            "g": ProviderConfig(id="g", base_url="https://gem.local/v1beta"),
        },
        models={
            "p/a": ModelSpec(id="p/a", provider="p", model_name="deepseek-chat", kind="chat", api="openai-completions"),
            "p/b": ModelSpec(id="p/b", provider="p", model_name="qwen2.5-32b", kind="chat", api="openai-completions"),
            "g/pro": ModelSpec(id="g/pro", provider="g", model_name="gemini-2.5-pro", kind="chat", api="google-genai"),
            "p/rr": ModelSpec(id="p/rr", provider="p", model_name="jina-rerank", kind="rerank", api="cohere-rerank"),
        },
        slots={
            "chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/a"),
            "chat.gem": SlotBinding(slot="chat.gem", kind="chat", primary="g/pro"),
            "rerank.default": SlotBinding(slot="rerank.default", kind="rerank", primary="p/rr"),
        },
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))

    assert len(router.list_models(kind="chat")) == 3
    assert set(router.list_slots(kind="chat").keys()) == {"chat.main", "chat.gem"}
    assert router.resolve_capability("chat.main").context_window == 128_000

    async def _run_with_override() -> str:
        with router.override_slot("chat.main", "p/b"):
            assert router.resolve_capability("chat.main").context_window == 32_000
            r = await router.chat("chat.main").complete([LlmMessage.text("user", "hi")])
            return r.content

    res_override, res_default = await asyncio.gather(
        _run_with_override(),
        router.chat("chat.main").complete([LlmMessage.text("user", "hi")]),
    )
    assert res_override == "qwen2.5-32b"
    assert res_default.content == "deepseek-chat"

    with pytest.raises(ModelNotFoundError):
        router.switch_slot("chat.main", "p/rr")

    gem_resp = await router.chat("chat.gem").complete(
        [LlmMessage.text("user", "hi")],
        options=ChatOptions(enable_thinking=True, thinking_budget_tokens=2048),
    )
    assert gem_resp.thinking == "先推演" and gem_resp.content == "再回答"

    rr_res = await router.rerank("rerank.default").rerank("q", ["doc0", "doc1"])
    assert rr_res.ok and rr_res.items[0].index == 1 and rr_res.items[0].document == "doc1"
    await client.aclose()
