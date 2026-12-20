"""M29b agent-llm 深度加固与外置数据目录专项回归测试。"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from tidaltolabs.agent_llm import (
    DEFAULT_CAPABILITY_REGISTRY,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_HANDOFF_POLICY,
    DEFAULT_MODEL_CAPABILITIES,
    DEFAULT_PRESET_REGISTRY,
    DEFAULT_PROVIDER_PRESETS,
    AnthropicMessagesAdapter,
    ChatOptions,
    DecisionQuestion,
    DecisionResult,
    FileConfigSource,
    GoogleGenAiAdapter,
    HandoffPolicy,
    JudgmentInput,
    JudgmentSpec,
    LlmContentBlock,
    LlmError,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelCapability,
    ModelCapabilityRegistry,
    ModelSpec,
    OpenAiCompletionsAdapter,
    OpenAiResponsesAdapter,
    ProviderConfig,
    ProviderPreset,
    ProviderPresetRegistry,
    RerankResult,
    RetryPolicy,
    RouterOptions,
    SlotBinding,
    ThinkTagStreamParser,
    ToolCallAccumulator,
    UnsupportedWireApiError,
    Verdict,
    WireApiRegistry,
    assemble_chat_request,
    build_judgment_messages,
    build_window_probe_messages,
    compute_backoff_delay,
    context_window_for,
    has_window_row,
    is_retryable_error,
    load_capabilities_file,
    load_capabilities_from_json,
    load_presets_file,
    load_presets_from_json,
    normalize_finish_reason,
    prepare_handoff_messages,
    run_judgment,
    strip_model_version_suffix,
    thinking_extra_body,
    to_anthropic_messages,
    to_google_genai_contents,
)
from tidaltolabs.agent_llm.adapters.base import _parse_retry_after, raise_for_inline_error
from tidaltolabs.agent_llm.adapters.systemone import SystemOneAdapter, register_systemone_adapter
from tidaltolabs.agent_llm.streaming import iter_sse_events


def test_data_catalog_validation_and_external_overrides(tmp_path: Path) -> None:
    """验证内置 JSON 数据目录完整加载、严格 Schema 校验与外部覆写隔离。"""
    assert len(DEFAULT_PROVIDER_PRESETS) == 16
    assert len(DEFAULT_MODEL_CAPABILITIES) == 63
    assert DEFAULT_PRESET_REGISTRY.get("generic") is not None

    # 1. presets 严格校验：未知键、重复 id、缺 generic、非法正则、非法 auth_type
    with pytest.raises(ValueError, match="未知字段"):
        load_presets_from_json({"schema_version": 1, "presets": [], "extra": 1})
    with pytest.raises(ValueError, match="schema_version"):
        load_presets_from_json({"schema_version": True, "presets": []})
    with pytest.raises(ValueError, match="未知字段"):
        load_presets_from_json({"schema_version": 1, "presets": [{"id": "a", "display_name": "A", "bogus": 1}]})
    with pytest.raises(ValueError, match="重复 id"):
        load_presets_from_json(
            {
                "schema_version": 1,
                "presets": [
                    {"id": "dup", "display_name": "D1"},
                    {"id": "DUP", "display_name": "D2"},
                ],
            }
        )
    with pytest.raises(ValueError, match="generic"):
        load_presets_from_json(
            {"schema_version": 1, "presets": [{"id": "x", "display_name": "X"}]},
            require_generic=True,
        )
    with pytest.raises(ValueError, match="正则无效"):
        load_presets_from_json(
            {"schema_version": 1, "presets": [{"id": "x", "display_name": "X", "url_patterns": ["[unclosed"]}]}
        )
    with pytest.raises(ValueError, match="default_auth_type"):
        load_presets_from_json(
            {"schema_version": 1, "presets": [{"id": "x", "display_name": "X", "default_auth_type": "oauth"}]}
        )

    # 外部覆写文件与独立加载
    preset_file = tmp_path / "custom_presets.json"
    preset_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "presets": [
                    {
                        "id": "corp_gw",
                        "display_name": "Corp GW",
                        "url_patterns": [r"://gw\.corp\.local(?:/|$)"],
                        "default_compat": {"supports_top_k": False},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert len(load_presets_file(preset_file)) == 1
    derived_presets = DEFAULT_PRESET_REGISTRY.with_override_file(preset_file)
    assert derived_presets.detect(ProviderConfig(id="g", base_url="https://gw.corp.local/v1")).id == "corp_gw"
    assert DEFAULT_PRESET_REGISTRY.get("corp_gw") is None
    derived_mem = DEFAULT_PRESET_REGISTRY.with_overrides([ProviderPreset(id="mem_gw", display_name="Mem GW")])
    assert derived_mem.get("mem_gw") is not None
    assert DEFAULT_PRESET_REGISTRY.get("mem_gw") is None
    standalone_presets = ProviderPresetRegistry.from_file(preset_file)
    assert standalone_presets.get("corp_gw") is not None

    # 2. capabilities 严格校验：未知键、bool 当 int、非法 enum、重复唯一键
    with pytest.raises(ValueError, match="未知字段"):
        load_capabilities_from_json({"schema_version": 1, "capabilities": [], "oops": True})
    with pytest.raises(ValueError, match="context_window"):
        load_capabilities_from_json(
            {"schema_version": 1, "capabilities": [{"match": "m1", "kind": "exact", "context_window": True}]}
        )
    with pytest.raises(ValueError, match="max_output_tokens"):
        load_capabilities_from_json(
            {"schema_version": 1, "capabilities": [{"match": "m1", "kind": "exact", "max_output_tokens": 0}]}
        )
    with pytest.raises(ValueError, match="thinking_toggle"):
        load_capabilities_from_json(
            {"schema_version": 1, "capabilities": [{"match": "m1", "kind": "exact", "thinking_toggle": "invalid"}]}
        )
    with pytest.raises(ValueError, match="重复键"):
        load_capabilities_from_json(
            {
                "schema_version": 1,
                "capabilities": [
                    {"match": "m1", "kind": "exact", "context_window": 4096},
                    {"match": "M1", "kind": "exact", "context_window": 8192},
                ],
            }
        )

    cap_file = tmp_path / "custom_caps.json"
    cap_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "capabilities": [
                    {
                        "match": "acme-llm-7b",
                        "kind": "exact",
                        "context_window": 65536,
                        "window_source": "measured",
                        "input_modalities": ["text", "image"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert len(load_capabilities_file(cap_file)) == 1
    derived_caps = DEFAULT_CAPABILITY_REGISTRY.with_override_file(cap_file)
    assert derived_caps.resolve("acme-llm-7b").context_window == 65_536
    assert DEFAULT_CAPABILITY_REGISTRY.has_window_row("acme-llm-7b") is False
    standalone_caps = ModelCapabilityRegistry.from_file(cap_file)
    assert standalone_caps.resolve("acme-llm-7b").input_modalities == frozenset({"text", "image"})


def test_suffix_stripping_window_matching_c21_and_thinking_extra_body() -> None:
    """验证发布后缀剥离、窗口二次精确回退、未知变体 32K 兜底与 thinking_extra_body 预设透传。"""
    cases = {
        "claude-sonnet-4-5-20250929": ("claude-sonnet-4-5", 200_000),
        "gpt-4o-2024-11-20": ("gpt-4o", 128_000),
        "gpt-4o-mini-2024-07-18": ("gpt-4o-mini", 128_000),
        "gemini-2.5-pro-preview-06-05": ("gemini-2.5-pro", 1_000_000),
        "gemini-3-pro-preview": ("gemini-3-pro", 1_000_000),
        "deepseek-v3-0324": ("deepseek-v3", 128_000),
        "claude-3-7-sonnet@20250219": ("claude-3-7-sonnet", 200_000),
        "claude-sonnet-4-5-20250929-v1:0": ("claude-sonnet-4-5", 200_000),
    }
    for raw_name, (expected_base, expected_window) in cases.items():
        assert strip_model_version_suffix(raw_name) == expected_base
        assert context_window_for(raw_name) == expected_window
        assert has_window_row(raw_name) is True

    # 未知/自定义变体仍安全回落 32K 且严守 C21 Qwen 策略
    for unknown_name in ("qwen3.8-27b-custom", "deepseek-r1-distill-qwen-32b", "gpt-4o-realtime-preview"):
        assert context_window_for(unknown_name) == DEFAULT_CONTEXT_WINDOW
        assert has_window_row(unknown_name) is False
    qwen_cap = DEFAULT_CAPABILITY_REGISTRY.resolve("qwen3.8-27b-custom")
    assert qwen_cap.thinking_toggle == "qwen_chat_template"
    assert qwen_cap.reasoning_field == "reasoning_content"

    # thinking_extra_body 透传 provider_preset 与 preset_compat
    assert thinking_extra_body("qwen3-32b", True) == {"chat_template_kwargs": {"enable_thinking": True}}
    assert thinking_extra_body("qwen3-32b", True, provider_preset="dashscope") == {"enable_thinking": True}
    assert thinking_extra_body(
        "unknown-local-m",
        True,
        provider_preset="generic",
        preset_compat={"thinking_control": "ollama"},
    ) == {"think": True}


@pytest.mark.asyncio
async def test_systemone_pluggable_registration_and_bounded_concurrency() -> None:
    """验证默认路由不内置 systemone、支持显式注册到 Router/Registry 并按信号量限制并发。"""
    import tidaltolabs.agent_llm as pkg

    assert "SystemOneAdapter" not in pkg.__all__
    assert not hasattr(pkg, "SystemOneAdapter")

    with pytest.raises(ValueError, match="max_concurrency"):
        SystemOneAdapter(max_concurrency=0)

    cfg = LlmKitConfig(
        providers={"dec": ProviderConfig(id="dec", base_url="http://dec.local")},
        models={
            "dec/s1": ModelSpec(
                id="dec/s1",
                provider="dec",
                model_name="d3",
                kind="decision",
                api="systemone",
                compat={"max_questions": 1},
            )
        },
        slots={"decision.default": SlotBinding(slot="decision.default", kind="decision", primary="dec/s1")},
    )
    router = LlmRouter(cfg)
    with pytest.raises(UnsupportedWireApiError):
        router.wire_registry.get_decision("systemone")

    # 显式注册到 WireApiRegistry 与 LlmRouter
    reg = WireApiRegistry()
    with pytest.raises(UnsupportedWireApiError):
        reg.get_decision("systemone")
    inst_reg = register_systemone_adapter(reg, max_concurrency=4)
    assert reg.get_decision("systemone") is inst_reg
    with pytest.raises(TypeError):
        register_systemone_adapter(object())

    active = 0
    max_seen = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, max_seen
        active += 1
        max_seen = max(max_seen, active)
        await asyncio.sleep(0.03)
        body = json.loads(request.content.decode("utf-8"))
        active -= 1
        answers = {k: {"noul": 0.9, "confidence": 0.9} for k in body["questions"]}
        return httpx.Response(200, json={"answers": answers})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        r_conc = LlmRouter(cfg, options=RouterOptions(http_client=hc))
        register_systemone_adapter(r_conc, max_concurrency=2)
        qs = {f"q{i}": DecisionQuestion(type="noul", instructions=f"q{i}") for i in range(6)}
        res = await r_conc.decision("decision.default").decide("state", qs)
        assert res.ok is True and len(res.answers) == 6
        assert max_seen <= 2
        await r_conc.aclose()
    await router.aclose()


def test_inline_error_classification_and_rfc7231_retry_after() -> None:
    """验证内联错误不再默认误判重试、状态码精确映射与 RFC 7231 Retry-After 解析。"""
    non_retryable_cases = [
        ("insufficient_quota", 402),
        ("billing_hard_limit_reached", 402),
        ("authentication_error", 401),
        ("permission_error", 403),
        ("invalid_api_key", 401),
        ("model_not_found", 404),
        ("failed_precondition", 400),
        ("bad_request", 400),
        ("weird_unlisted_code", 502),
    ]
    for code, expected_status in non_retryable_cases:
        with pytest.raises(LlmError) as exc_info:
            raise_for_inline_error({"error": {"code": code, "message": "boom"}}, "p", "openai-completions")
        assert exc_info.value.retryable is False
        assert exc_info.value.status_code == expected_status

    # 非结构化字符串 error 同样置 retryable=False
    with pytest.raises(LlmError) as exc_str:
        raise_for_inline_error({"error": "unknown inline text"}, "p", "openai-completions")
    assert exc_str.value.retryable is False and exc_str.value.status_code == 502

    # 明确的瞬时错误依然可重试
    with pytest.raises(LlmError) as exc_rl:
        raise_for_inline_error({"error": {"status": "RESOURCE_EXHAUSTED", "message": "slow down"}}, "p", "google-genai")
    assert exc_rl.value.retryable is True and exc_rl.value.status_code == 429

    # RFC 7231 HTTP-date Retry-After（未来时间与无 tz 格式）
    future_dt = datetime.now(timezone.utc) + timedelta(seconds=15)
    parsed_future = _parse_retry_after(
        httpx.Response(429, headers={"Retry-After": format_datetime(future_dt, usegmt=True)})
    )
    assert parsed_future is not None and 5.0 <= parsed_future <= 20.0
    parsed_past = _parse_retry_after(httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}))
    assert parsed_past == 0.0
    naive_future = (datetime.now(timezone.utc) + timedelta(seconds=12)).strftime("%a, %d %b %Y %H:%M:%S")
    parsed_naive = _parse_retry_after(httpx.Response(429, headers={"Retry-After": naive_future}))
    assert parsed_naive is not None and 2.0 <= parsed_naive <= 15.0

    # max_retry_after_seconds 生效
    policy = RetryPolicy(
        max_attempts=3,
        base_delay_seconds=1.0,
        max_delay_seconds=4.0,
        max_retry_after_seconds=30.0,
        jitter_ratio=0.0,
    )
    err_big_ra = LlmError("RATE", "429", status_code=429, retryable=True, retry_after=25.0)
    assert compute_backoff_delay(1, policy, exc=err_big_ra) == pytest.approx(25.0)
    err_huge_ra = LlmError("RATE", "429", status_code=429, retryable=True, retry_after=999.0)
    assert compute_backoff_delay(1, policy, exc=err_huge_ra) == pytest.approx(30.0)
    assert is_retryable_error(LlmError("LLM_STREAM_INVALID_JSON", "bad", status_code=502, retryable=True)) is True


@pytest.mark.asyncio
async def test_openai_responses_text_merge_tool_deltas_and_failed_status() -> None:
    """验证 Responses 装配无 generationConfig、text 浅合并、流式工具增量及 failed 状态处理。"""
    p = ProviderConfig.from_preset("openai", api_key="sk")
    m = ModelSpec(id="oa/o3", provider="openai", model_name="o3", kind="chat", api="openai-responses")
    req = assemble_chat_request(
        provider=p,
        model=m,
        messages=[LlmMessage.text("user", "hi")],
        options=ChatOptions(
            enable_thinking=True,
            response_format={"type": "json_object"},
            extra_params={"text": {"verbosity": "low"}},
        ),
    )
    assert "generationConfig" not in req.body
    assert req.body["text"] == {"format": {"type": "json_object"}, "verbosity": "low"}
    assert req.body["reasoning"] == {"effort": "medium", "summary": "auto"}

    sse = "".join(
        [
            'data: {"type":"response.output_item.added",'
            '"item":{"id":"fc_item_1","type":"function_call","call_id":"call_1","name":"lookup"}}\n\n',
            'data: {"type":"response.function_call_arguments.delta","item_id":"fc_item_1","delta":"{\\"q\\": "}\n\n',
            'data: {"type":"response.function_call_arguments.delta","item_id":"fc_item_1","delta":"\\"abc\\"}"}\n\n',
            'data: {"type":"response.function_call_arguments.done",'
            '"item_id":"fc_item_1","arguments":"{\\"q\\": \\"abc\\"}"}\n\n',
            'data: {"type":"response.completed",'
            '"response":{"status":"completed","usage":{"input_tokens":5,"output_tokens":5}}}\n\n',
        ]
    )
    adapter = OpenAiResponsesAdapter()
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=sse))) as hc:
        chunks = [
            c async for c in adapter.stream(client=hc, provider=p, model=m, messages=[LlmMessage.text("user", "hi")])
        ]
    deltas = [c for c in chunks if c.kind == "tool_call_delta"]
    assert len(deltas) == 2
    assert chunks[-1].tool_calls[0].id == "call_1"
    assert chunks[-1].tool_calls[0].arguments == {"q": "abc"}

    # complete() status="failed" 与 inline error
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"status": "failed"}))
    ) as hc:
        with pytest.raises(LlmError) as exc_failed:
            await adapter.complete(client=hc, provider=p, model=m, messages=[LlmMessage.text("user", "hi")])
        assert exc_failed.value.error_code == "UPSTREAM_RESPONSE_FAILED"
        assert exc_failed.value.retryable is False

    # stream() response.failed 复用 raise_for_inline_error
    err_sse = (
        'data: {"type":"response.failed",'
        '"response":{"error":{"code":"insufficient_quota","message":"no quota"}}}\n\n'
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=err_sse))) as hc:
        with pytest.raises(LlmError) as exc_sf:
            async for _ in adapter.stream(client=hc, provider=p, model=m, messages=[LlmMessage.text("user", "hi")]):
                pass
        assert exc_sf.value.retryable is False and exc_sf.value.status_code == 402


@pytest.mark.asyncio
async def test_anthropic_multi_thinking_redacted_budget_and_placeholder() -> None:
    """验证 Anthropic 多 thinking 独立签名、redacted_thinking、预算钳制与空消息占位。"""
    p = ProviderConfig.from_preset("anthropic", api_key="sk-ant")
    m = ModelSpec(
        id="ant/sonnet",
        provider="anthropic",
        model_name="claude-sonnet-4-5",
        kind="chat",
        api="anthropic-messages",
        max_output_tokens=2048,
    )
    # thinking_budget_tokens=0 钳制到 1024 + max_tokens 触顶钳制诊断
    req_zero = assemble_chat_request(
        provider=p,
        model=m,
        messages=[LlmMessage.text("user", "hi")],
        options=ChatOptions(enable_thinking=True, thinking_budget_tokens=0, max_tokens=512),
    )
    assert req_zero.body["thinking"]["budget_tokens"] == 1024
    assert any("clamped_min_anthropic_thinking_budget:0->1024" in d for d in req_zero.diagnostics)

    req_cap = assemble_chat_request(
        provider=p,
        model=m,
        messages=[LlmMessage.text("user", "hi")],
        options=ChatOptions(enable_thinking=True, thinking_budget_tokens=2500, max_tokens=1000),
    )
    assert req_cap.body["max_tokens"] == 2048
    assert req_cap.body["thinking"]["budget_tokens"] == 1024
    assert any("clamped_anthropic_max_tokens" in d for d in req_cap.diagnostics)
    assert any("clamped_anthropic_thinking_budget" in d for d in req_cap.diagnostics)

    # 多 thinking 独立 signature + redacted_thinking（complete 与 stream）
    adapter = AnthropicMessagesAdapter()
    body_multi = {
        "model": "claude-sonnet-4-5",
        "stop_reason": "end_turn",
        "content": [
            {"type": "thinking", "thinking": "t1", "signature": "sig1"},
            {"type": "redacted_thinking", "data": "enc_blob_1"},
            {"type": "thinking", "thinking": "t2", "signature": "sig2"},
            {"type": "text", "text": "final"},
        ],
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=body_multi))
    ) as hc:
        resp = await adapter.complete(client=hc, provider=p, model=m, messages=[LlmMessage.text("user", "hi")])
    assert len(resp.thinking_blocks) == 3
    asst = resp.to_assistant_message()
    assert [(b.type, b.signature, b.data) for b in asst.blocks[:3]] == [
        ("thinking", "sig1", ""),
        ("redacted_thinking", None, "enc_blob_1"),
        ("thinking", "sig2", ""),
    ]

    # 同模型已验证保留 redacted_thinking；跨模型剥离 redacted_thinking
    req_same = assemble_chat_request(provider=p, model=m, messages=[LlmMessage.text("user", "q"), asst])
    assert any(b.get("type") == "redacted_thinking" for b in req_same.body["messages"][1]["content"])
    req_cross = assemble_chat_request(
        provider=ProviderConfig.from_preset("openai", api_key="k"),
        model=ModelSpec(id="oa/4o", provider="openai", model_name="gpt-4o", kind="chat", api="openai-completions"),
        messages=[LlmMessage.text("user", "q"), asst],
    )
    assert "stripped_redacted_thinking" in req_cross.diagnostics

    # 过滤后为空的 assistant 回填 empty_message_placeholder 防吞消息
    _, ant_empty = to_anthropic_messages(
        [LlmMessage.text("user", "hi"), LlmMessage(role="assistant", blocks=(LlmContentBlock(type="text", text=""),))]
    )
    assert len(ant_empty) == 2
    assert ant_empty[1]["content"] == [{"type": "text", "text": DEFAULT_HANDOFF_POLICY.empty_message_placeholder}]

    # complete() 调 raise_for_inline_error
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"error": {"type": "authentication_error", "message": "bad key"}})
        )
    ) as hc:
        with pytest.raises(LlmError) as exc_ant:
            await adapter.complete(client=hc, provider=p, model=m, messages=[LlmMessage.text("user", "hi")])
        assert exc_ant.value.status_code == 401 and exc_ant.value.retryable is False

    # 流式多 thinking + redacted_thinking
    def _ev(ev_name: str, payload: dict[str, Any]) -> str:
        return f"event: {ev_name}\ndata: {json.dumps(payload)}\n\n"

    sse = "".join(
        [
            _ev("content_block_start", {"index": 0, "content_block": {"type": "thinking"}}),
            _ev("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": "a"}}),
            _ev("content_block_delta", {"index": 0, "delta": {"type": "signature_delta", "signature": "sA"}}),
            _ev("content_block_start", {"index": 1, "content_block": {"type": "redacted_thinking", "data": "rB"}}),
            _ev("content_block_start", {"index": 2, "content_block": {"type": "thinking"}}),
            _ev("content_block_delta", {"index": 2, "delta": {"type": "thinking_delta", "thinking": "c"}}),
            _ev("content_block_delta", {"index": 2, "delta": {"type": "signature_delta", "signature": "sC"}}),
            _ev("message_delta", {"delta": {"stop_reason": "end_turn"}}),
        ]
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=sse))) as hc:
        chunks = [
            c async for c in adapter.stream(client=hc, provider=p, model=m, messages=[LlmMessage.text("user", "hi")])
        ]
    assert [(b.type, b.thinking, b.signature, b.data) for b in chunks[-1].thinking_blocks] == [
        ("thinking", "a", "sA", ""),
        ("redacted_thinking", "", None, "rB"),
        ("thinking", "c", "sC", ""),
    ]


@pytest.mark.asyncio
async def test_openai_completions_think_fallback_list_content_and_streaming_fixes() -> None:
    """验证 <think> 兜底、流式 reasoning 回落、list content、重复工具名与多块 <think> 解析。"""
    # 1. ThinkTagStreamParser 正文后与多块 <think>
    parser = ThinkTagStreamParser()
    events = (
        parser.feed("pre<thi")
        + parser.feed("nk>r1</thi")
        + parser.feed("nk>mid<think>r2</think>post")
        + parser.flush()
    )
    assert "".join(t for k, t in events if k == "thinking") == "r1r2"
    assert "".join(t for k, t in events if k == "content") == "premidpost"

    # 2. ToolCallAccumulator 重复完整名 vs 真分片
    acc = ToolCallAccumulator()
    acc.feed_delta([{"index": 0, "id": "c1", "function": {"name": "search", "arguments": '{"a":'}}])
    acc.feed_delta([{"index": 0, "function": {"name": "search", "arguments": "1}"}}])
    acc.feed_delta([{"index": 1, "id": "c2", "function": {"name": "get_", "arguments": "{}"}}])
    acc.feed_delta([{"index": 1, "function": {"name": "time", "arguments": ""}}])
    calls = acc.build()
    assert calls[0].name == "search" and calls[0].arguments == {"a": 1}
    assert calls[1].name == "get_time"

    # 3. extract_mode="reasoning_content" 但无结构化推理增量时仍保留 <think> 兜底 + list 形态 content + 流式回落
    p_ds = ProviderConfig.from_preset("deepseek", api_key="k")
    m_ds = ModelSpec(
        id="ds/r1",
        provider="deepseek",
        model_name="deepseek-reasoner",
        kind="chat",
        api="openai-completions",
    )
    adapter = OpenAiCompletionsAdapter()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": [{"type": "text", "text": "<think>内嵌</think>正文"}]},
                        }
                    ]
                },
            )
        )
    ) as hc:
        comp_resp = await adapter.complete(
            client=hc,
            provider=p_ds,
            model=m_ds,
            messages=[LlmMessage.text("user", "hi")],
        )
    assert comp_resp.thinking == "内嵌" and comp_resp.content == "正文"

    sse_fallback = "".join(
        [
            'data: {"choices":[{"delta":{"reasoning_content":"只有推理没有正文"},"finish_reason":null}]}\n\n',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
        ]
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=sse_fallback))
    ) as hc:
        chunks = [
            c
            async for c in adapter.stream(
                client=hc,
                provider=p_ds,
                model=m_ds,
                messages=[LlmMessage.text("user", "hi")],
            )
        ]
    assert "".join(c.delta for c in chunks if c.kind == "content_delta") == "只有推理没有正文"

    # 4. 流式畸形 JSON 在 strict_json=True 下抛 LLM_STREAM_INVALID_JSON
    bad_sse = "data: {not-valid-json\n\n"
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=bad_sse))) as hc:
        with pytest.raises(LlmError) as exc_bad_sse:
            async for _ in adapter.stream(
                client=hc,
                provider=p_ds,
                model=m_ds,
                messages=[LlmMessage.text("user", "hi")],
            ):
                pass
        assert exc_bad_sse.value.error_code == "LLM_STREAM_INVALID_JSON"

        # 默认非 strict 仍容错
        async with hc.stream("GET", "http://x.local") as resp:
            items = [item async for item in iter_sse_events(resp, strict_json=False)]
        assert items == [("message", {"raw": "{not-valid-json"})]


@pytest.mark.asyncio
async def test_google_prompt_feedback_call_id_lookup_and_finish_reasons() -> None:
    """验证 Google promptFeedback.blockReason、tool_result.name 反查、functionCall.id 与新增 finish_reason。"""
    for raw in ("image_safety", "jailbreak", "prompt_blocked"):
        assert normalize_finish_reason(raw) == "content_filter"

    _, contents = to_google_genai_contents(
        [
            LlmMessage.text("user", "go"),
            LlmMessage(
                role="assistant",
                blocks=(LlmContentBlock(type="tool_call", call_id="fc_99", name="weather", arguments={"city": "SH"}),),
            ),
            LlmMessage(
                role="tool",
                blocks=(LlmContentBlock(type="tool_result", call_id="fc_99", name="", content="sunny"),),
            ),
        ]
    )
    fr = contents[2]["parts"][0]["functionResponse"]
    assert fr["name"] == "weather" and fr["id"] == "fc_99"

    adapter = GoogleGenAiAdapter()
    p_gg = ProviderConfig.from_preset("google", api_key="k")
    m_gg = ModelSpec(id="g/f", provider="google", model_name="gemini-2.5-flash", kind="chat", api="google-genai")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
        )
    ) as hc:
        resp_blk = await adapter.complete(
            client=hc,
            provider=p_gg,
            model=m_gg,
            messages=[LlmMessage.text("user", "bad")],
        )
        assert resp_blk.normalized_finish_reason == "content_filter"

    sse_blk = 'data: {"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"}}\n\n'
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=sse_blk))) as hc:
        chunks = [
            c
            async for c in adapter.stream(
                client=hc,
                provider=p_gg,
                model=m_gg,
                messages=[LlmMessage.text("user", "bad")],
            )
        ]
        assert chunks[-1].normalized_finish_reason == "content_filter"

    # functionCall.id 原样保留
    fc_body = {
        "candidates": [{"content": {"parts": [{"functionCall": {"id": "native_id_7", "name": "f", "args": {}}}]}}]
    }
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json=fc_body)
        )
    ) as hc:
        resp_fc = await adapter.complete(client=hc, provider=p_gg, model=m_gg, messages=[LlmMessage.text("user", "go")])
        assert resp_fc.tool_calls[0].id == "native_id_7"


@pytest.mark.asyncio
async def test_router_inflight_safety_retry_for_decision_rerank_and_file_config_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证 Router 在途借用防误关、Decision/Rerank 重试与 CancelledError、以及 FileConfigSource 告警日志。"""
    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="http://svc.local")},
        models={
            "p/c": ModelSpec(id="p/c", provider="p", model_name="m", kind="chat", api="openai-completions"),
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/c")},
    )
    router = LlmRouter(cfg)
    provider = cfg.providers["p"]
    # 在途借用期间调用 aclose() 不应强关仍在途客户端，退出后自动关闭
    async with router._borrow_http_client(provider) as active:
        await router.aclose()
        assert active.is_closed is False
        assert id(active) in router._retired_clients
    assert active.is_closed is True
    assert not router._retired_clients

    # Decision 与 Rerank 重试（瞬时 Result 与异常）+ disable_retry + CancelledError 上抛
    dec_calls = 0

    class _FlakyDecisionAdapter:
        async def decide(self, **_kwargs: Any) -> DecisionResult:
            nonlocal dec_calls
            dec_calls += 1
            if dec_calls == 1:
                return DecisionResult(ok=False, error_code="DECISION_TIMEOUT")
            if dec_calls == 2:
                raise LlmError("LLM_NETWORK_ERROR", "net", status_code=503, retryable=True)
            return DecisionResult(ok=True, model="flaky")

    rerank_calls = 0

    class _FlakyRerankAdapter:
        async def rerank(self, **_kwargs: Any) -> RerankResult:
            nonlocal rerank_calls
            rerank_calls += 1
            if rerank_calls == 1:
                return RerankResult(ok=True, fallback_used=True, error_code="RERANK_HTTP_503")
            return RerankResult(ok=True, items=(), model="rr", fallback_used=False)

    rr_cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="http://svc.local")},
        models={
            "p/d": ModelSpec(id="p/d", provider="p", model_name="d", kind="decision", api="flaky-dec"),
            "p/r": ModelSpec(id="p/r", provider="p", model_name="r", kind="rerank", api="flaky-rr"),
        },
        slots={
            "decision.default": SlotBinding(slot="decision.default", kind="decision", primary="p/d", fail_open=True),
            "rerank.default": SlotBinding(slot="rerank.default", kind="rerank", primary="p/r", fail_open=True),
        },
    )
    r_retry = LlmRouter(
        rr_cfg,
        options=RouterOptions(
            retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.0, max_delay_seconds=0.0, jitter_ratio=0.0)
        ),
    )
    r_retry.wire_registry.register_decision("flaky-dec", _FlakyDecisionAdapter())
    r_retry.wire_registry.register_rerank("flaky-rr", _FlakyRerankAdapter())
    assert (await r_retry.decision().decide("s", {})).ok is True and dec_calls == 3
    assert (await r_retry.rerank().rerank("q", ["a"])).fallback_used is False and rerank_calls == 2

    dec_calls = 0
    assert (await r_retry.decision().decide("s", {}, disable_retry=True)).ok is False and dec_calls == 1

    class _CancelAdapter:
        async def decide(self, **_kwargs: Any) -> DecisionResult:
            raise asyncio.CancelledError

    r_retry.wire_registry.register_decision("flaky-dec", _CancelAdapter())
    with pytest.raises(asyncio.CancelledError):
        await r_retry.decision().decide("s", {})
    await r_retry.aclose()

    # FileConfigSource.load 异步与 watch 坏文件告警日志
    cfg_path = tmp_path / "llm.json"
    cfg_path.write_text(json.dumps({"providers": [], "models": [], "slots": {}}), encoding="utf-8")
    src = FileConfigSource(cfg_path, poll_interval_sec=0.2)
    loaded = await src.load()
    assert loaded.providers == {}
    stop = src.watch(lambda _cfg: _noop_async())
    try:
        with caplog.at_level(logging.WARNING):
            await asyncio.sleep(0.05)
            cfg_path.write_text("{broken json", encoding="utf-8")
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 3.0
            while loop.time() < deadline:
                if any("热重载配置文件" in rec.message for rec in caplog.records):
                    break
                await asyncio.sleep(0.02)
        assert any("热重载配置文件" in rec.message for rec in caplog.records)
    finally:
        stop()


async def _noop_async() -> None:
    return None


@pytest.mark.asyncio
async def test_judgment_overrides_validate_bug_break_tool_choice_and_english_defaults() -> None:
    """验证 judgment 白名单、校验代码异常零重试、单工具自动绑定与语言中性英文默认文案。"""
    # 英文默认文案检查
    j_msgs = build_judgment_messages("Task", [], "")
    assert "Please output" in j_msgs[1].plain_text()
    probe_msgs = build_window_probe_messages(100, "H1", "M1")
    assert "HEAD_TOKEN" in probe_msgs[0].plain_text() and "MIDDLE_TOKEN" in probe_msgs[0].plain_text()
    custom_policy = HandoffPolicy(empty_message_placeholder="[EMPTY]")
    _, anth = to_anthropic_messages(
        [LlmMessage.text("user", "hi"), LlmMessage(role="assistant", blocks=())],
        handoff_policy=custom_policy,
    )
    assert anth[1]["content"] == [{"type": "text", "text": "[EMPTY]"}]
    handoff_degraded = prepare_handoff_messages(
        [LlmMessage(role="user", blocks=(LlmContentBlock(type="image", url="https://a/b.png"),))],
        target_model="deepseek-chat",
        handoff_policy=HandoffPolicy(unsupported_modality_template="[NO {label}]"),
    )
    assert handoff_degraded[0].plain_text() == "[NO image]"

    seen_bodies: list[dict[str, Any]] = []
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        seen_bodies.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {"id": "t1", "type": "function", "function": {"name": "emit", "arguments": '{"x": 1}'}}
                            ],
                        },
                    }
                ]
            },
        )

    cfg = LlmKitConfig(
        providers={"z": ProviderConfig.from_preset("zhipu", api_key="k", id="z")},
        models={
            "z/glm": ModelSpec(id="z/glm", provider="z", model_name="glm-4.5", kind="chat", api="openai-completions"),
        },
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="z/glm")},
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        router = LlmRouter(cfg, options=RouterOptions(http_client=hc))
        spec = JudgmentSpec(
            name="bug_val",
            output="tool",
            output_tool=[{"type": "function", "function": {"name": "emit", "parameters": {"type": "object"}}}],
            max_attempts=3,
            failure_policy="fail_closed",
            max_tokens=128,
            chat_options_overrides={"clear_thinking": True, "unsupported_param_policy": "drop"},
            validate=lambda _v: _raise_type_error(),
        )
        res = await run_judgment(spec, lambda _a, _r: JudgmentInput("inst", [], "do"), router=router)
        assert res.outcome == "failed" and res.error == "exception"
        assert isinstance(res.exception, TypeError)
        assert calls == 1
        assert seen_bodies[0]["tool_choice"] == {"type": "function", "function": {"name": "emit"}}
        assert seen_bodies[0]["thinking"]["clear_thinking"] is True
        await router.aclose()


def _raise_type_error() -> Verdict:
    raise TypeError("validator code bug")


@pytest.mark.asyncio
async def test_m29b_responses_and_tool_call_accumulator_regressions() -> None:
    """回归验证 M29b：OpenAiResponsesAdapter 跨 item_id/call_id 参数合并与流末 flush。"""
    # 1. [P0] OpenAiResponsesAdapter.stream() 跨 item_id / call_id 合并参数
    p_oa = ProviderConfig.from_preset("openai", api_key="sk")
    m_resp = ModelSpec(id="oa/o3", provider="openai", model_name="o3", kind="chat", api="openai-responses")
    sse_mismatch = "".join(
        [
            'data: {"type":"response.output_item.added",'
            '"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"search"}}\n\n',
            'data: {"type":"response.function_call_arguments.delta",'
            '"call_id":"call_1","delta":"{\\"q\\":\\"hi\\"}"}\n\n',
            'data: {"type":"response.output_item.done",'
            '"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"search"}}\n\n',
        ]
    )
    adapter_resp = OpenAiResponsesAdapter()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=sse_mismatch))
    ) as hc:
        chunks = [
            c
            async for c in adapter_resp.stream(
                client=hc,
                provider=p_oa,
                model=m_resp,
                messages=[LlmMessage.text("user", "go")],
            )
        ]
    assert chunks[-1].tool_calls[0].id == "call_1"
    assert chunks[-1].tool_calls[0].arguments == {"q": "hi"}

    # 未闭合但已有参数的槽位流末 flush
    sse_unclosed = "".join(
        [
            'data: {"type":"response.output_item.added",'
            '"item":{"id":"fc_u","type":"function_call","call_id":"call_u","name":"calc"}}\n\n',
            'data: {"type":"response.function_call_arguments.delta","call_id":"call_u","delta":"{\\"x\\":42}"}\n\n',
        ]
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=sse_unclosed))
    ) as hc:
        u_chunks = [
            c
            async for c in adapter_resp.stream(
                client=hc,
                provider=p_oa,
                model=m_resp,
                messages=[LlmMessage.text("user", "go")],
            )
        ]
    assert len(u_chunks[-1].tool_calls) == 1
    assert u_chunks[-1].tool_calls[0].arguments == {"x": 42}


@pytest.mark.asyncio
async def test_m29b_inline_error_and_anthropic_error_regressions() -> None:
    """回归验证 M29b：ToolCallAccumulator、内联错误 Unicode/数字 status 与 Anthropic error 事件。"""
    # 2. [P1] ToolCallAccumulator：同 index 不同 id 分配新槽位 + 累积式全名覆写
    acc = ToolCallAccumulator()
    acc.feed_delta([{"index": 0, "id": "id_a", "function": {"name": "get_", "arguments": "{}"}}])
    acc.feed_delta([{"index": 0, "id": "id_a", "function": {"name": "get_weather", "arguments": ""}}])
    acc.feed_delta([{"index": 0, "id": "id_b", "function": {"name": "ping", "arguments": '{"n":1}'}}])
    built = acc.build()
    assert len(built) == 2
    assert (built[0].id, built[0].name) == ("id_a", "get_weather")
    assert (built[1].id, built[1].name, built[1].arguments) == ("id_b", "ping", {"n": 1})

    # 3. [P1] raise_for_inline_error 处理 Unicode 数字 "²" 与数字 status
    with pytest.raises(LlmError) as exc_sup:
        raise_for_inline_error({"error": {"code": "²", "message": "odd"}}, "p", "openai-completions")
    assert exc_sup.value.status_code == 502 and exc_sup.value.retryable is False

    with pytest.raises(LlmError) as exc_num_status:
        raise_for_inline_error({"error": {"status": 429, "message": "busy"}}, "p", "openai-completions")
    assert exc_num_status.value.status_code == 429 and exc_num_status.value.retryable is True

    with pytest.raises(LlmError) as exc_str_status:
        raise_for_inline_error({"error": {"status": "503", "message": "down"}}, "p", "openai-completions")
    assert exc_str_status.value.status_code == 503 and exc_str_status.value.retryable is True

    # 4. [P1] AnthropicMessagesAdapter.stream() 错误事件复用 raise_for_inline_error
    p_ant = ProviderConfig.from_preset("anthropic", api_key="sk-ant")
    m_ant = ModelSpec(
        id="ant/s",
        provider="anthropic",
        model_name="claude-sonnet-4-5",
        kind="chat",
        api="anthropic-messages",
    )
    adapter_ant = AnthropicMessagesAdapter()
    for err_type, exp_status, exp_retry in (
        ("authentication_error", 401, False),
        ("permission_error", 403, False),
        ("not_found_error", 404, False),
        ("request_too_large", 413, False),
        ("api_error", 502, True),
        ("rate_limit_error", 429, True),
    ):
        err_sse = f'event: error\ndata: {json.dumps({"error": {"type": err_type, "message": err_type}})}\n\n'
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r, body=err_sse: httpx.Response(200, text=body))
        ) as hc:
            with pytest.raises(LlmError) as exc_ae:
                async for _ in adapter_ant.stream(
                    client=hc,
                    provider=p_ant,
                    model=m_ant,
                    messages=[LlmMessage.text("user", "hi")],
                ):
                    pass
            assert exc_ae.value.status_code == exp_status
            assert exc_ae.value.retryable is exp_retry


@pytest.mark.asyncio
async def test_m29b_router_closed_watch_retry_and_decision_prompt_regressions(tmp_path: Path) -> None:
    """回归验证 M29b：路由器关闭拒借/竞态回收、watch 失败重试与决策提示词默认模板。"""
    import contextlib
    from collections.abc import AsyncIterator

    from tidaltolabs.agent_llm import ChatStructuredDecisionAdapter

    # 5. [P1] LlmRouter.aclose() 后 _closed=True 拒绝新建；创建期间关闭立即回收新建客户端
    cfg_r = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="http://svc.local")},
        models={"p/c": ModelSpec(id="p/c", provider="p", model_name="m", kind="chat", api="openai-completions")},
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/c")},
    )
    router_closed = LlmRouter(cfg_r)
    await router_closed.aclose()
    with pytest.raises(LlmError) as exc_rc:
        async with router_closed._borrow_http_client(cfg_r.providers["p"]):
            pass
    assert exc_rc.value.error_code == "ROUTER_CLOSED"

    created_gate = asyncio.Event()
    proceed_gate = asyncio.Event()
    created_holder: list[httpx.AsyncClient] = []
    exited_holder = {"count": 0}

    @contextlib.asynccontextmanager
    async def _slow_factory(_provider: ProviderConfig) -> AsyncIterator[httpx.AsyncClient]:
        created_gate.set()
        await asyncio.wait_for(proceed_gate.wait(), timeout=5.0)
        async with httpx.AsyncClient() as c:
            created_holder.append(c)
            yield c
        exited_holder["count"] += 1

    router_race = LlmRouter(cfg_r, options=RouterOptions(http_client_factory=_slow_factory, loop_isolated_clients=True))

    async def _borrow_task() -> None:
        async with router_race._borrow_http_client(cfg_r.providers["p"]):
            pass

    t_borrow = asyncio.create_task(_borrow_task())
    await asyncio.wait_for(created_gate.wait(), timeout=5.0)
    await router_race.aclose()
    proceed_gate.set()
    with pytest.raises(LlmError) as exc_race:
        await t_borrow
    assert exc_race.value.error_code == "ROUTER_CLOSED"
    assert len(created_holder) == 1 and created_holder[0].is_closed is True
    assert exited_holder["count"] == 1
    assert len(router_race._loop_clients) == 0

    # 6. [P1] FileConfigSource.watch() 回调失败时不更新 last_mtime，下一轮继续重试直到成功
    cfg_watch = tmp_path / "watch_retry.json"
    cfg_watch.write_text(json.dumps({"providers": [], "models": [], "slots": {}}), encoding="utf-8")
    src = FileConfigSource(cfg_watch, poll_interval_sec=0.2)
    attempts = 0
    succeeded = asyncio.Event()

    async def _flaky_on_change(_cfg: LlmKitConfig) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient reload failure")
        succeeded.set()

    stop = src.watch(_flaky_on_change)
    try:
        await asyncio.sleep(0.05)
        cfg_watch.write_text(json.dumps({"providers": [{"id": "p", "base_url": "http://x"}], "models": []}), "utf-8")
        await asyncio.wait_for(succeeded.wait(), timeout=3.0)
        assert attempts >= 2
    finally:
        stop()

    # 7. [P1] ChatStructuredDecisionAdapter 英文默认提示词与自定义模板
    qs = {"q1": DecisionQuestion(type="noul", instructions="is ok?")}
    default_prompt = ChatStructuredDecisionAdapter._build_prompt("hello", qs)
    assert "structured classification" in default_prompt.lower()
    assert "Input state:" in default_prompt
    custom_prompt = ChatStructuredDecisionAdapter._build_prompt("hello", qs, prompt_template="S={state}|Q={questions}")
    assert custom_prompt.startswith("S=hello|Q=")


@pytest.mark.asyncio
async def test_m29b_assembly_sse_google_and_config_regressions() -> None:
    """回归验证 M29b：assembly 浅合并/思考预算、SSE 空格规则、Google finishReason 与严格配置校验。"""
    from tidaltolabs.agent_llm import ProviderConfigError, parse_config_dict

    p_oa = ProviderConfig.from_preset("openai", api_key="sk")
    p_ant = ProviderConfig.from_preset("anthropic", api_key="sk-ant")

    # 8. [P2] assembly: Responses reasoning 浅合并 & Anthropic 自动抬升/不可满足最小思考预算诊断
    m_resp_keep = ModelSpec(
        id="oa/o3k",
        provider="openai",
        model_name="o3",
        kind="chat",
        api="openai-responses",
        compat={"strip_conflicting_thinking_keys": False},
    )
    req_merge = assemble_chat_request(
        provider=p_oa,
        model=m_resp_keep,
        messages=[LlmMessage.text("user", "hi")],
        options=ChatOptions(
            reasoning_effort="high",
            extra_params={"reasoning": {"generate_summary": "concise"}},
        ),
    )
    assert req_merge.body["reasoning"] == {
        "effort": "high",
        "summary": "auto",
        "generate_summary": "concise",
    }

    m_ant_ok = ModelSpec(
        id="ant/ok",
        provider="anthropic",
        model_name="claude-sonnet-4-5",
        kind="chat",
        api="anthropic-messages",
        max_output_tokens=8192,
    )
    req_raised = assemble_chat_request(
        provider=p_ant,
        model=m_ant_ok,
        messages=[LlmMessage.text("user", "hi")],
        options=ChatOptions(enable_thinking=True, thinking_budget_tokens=2048, max_tokens=512),
    )
    assert req_raised.body["max_tokens"] == 3072
    assert "raised_anthropic_max_tokens:512->3072" in req_raised.diagnostics

    m_ant_tiny = ModelSpec(
        id="ant/tiny",
        provider="anthropic",
        model_name="claude-sonnet-4-5",
        kind="chat",
        api="anthropic-messages",
        max_output_tokens=1024,
    )
    req_tiny = assemble_chat_request(
        provider=p_ant,
        model=m_ant_tiny,
        messages=[LlmMessage.text("user", "hi")],
        options=ChatOptions(enable_thinking=True, thinking_budget_tokens=1024, temperature=0.2),
    )
    assert "thinking" not in req_tiny.body
    assert req_tiny.body["temperature"] == pytest.approx(0.2)
    assert "anthropic_thinking_budget_unsatisfiable:1024" in req_tiny.diagnostics

    # 9. [P2] iter_sse_events WHATWG §9.2.6 仅剥离单个空格（多行 data 中第二行保留多余前导空格）
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="data:  a\ndata:  b\n\n"))
    ) as hc:
        async with hc.stream("GET", "http://x.local") as resp:
            events_raw = [ev async for ev in iter_sse_events(resp, strict_json=False)]
    assert events_raw == [("message", {"raw": "a\n b"})]

    # 10. [P2] GoogleGenAiAdapter.stream() 已有 cand.finishReason 时不被 promptFeedback 覆盖
    sse_gg = "".join(
        [
            'data: {"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"ok"}]}}]}\n\n',
            'data: {"promptFeedback":{"blockReason":"SAFETY"}}\n\n',
        ]
    )
    adapter_gg = GoogleGenAiAdapter()
    p_gg = ProviderConfig.from_preset("google", api_key="k")
    m_gg = ModelSpec(id="g/f", provider="google", model_name="gemini-2.5-flash", kind="chat", api="google-genai")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=sse_gg))) as hc:
        gg_chunks = [
            c
            async for c in adapter_gg.stream(
                client=hc,
                provider=p_gg,
                model=m_gg,
                messages=[LlmMessage.text("user", "hi")],
            )
        ]
    assert gg_chunks[-1].normalized_finish_reason == "stop"

    # 11. [P2] config.py：auth.type="none" 忽略顶层 api_key + 严格数值校验
    cfg_none = parse_config_dict(
        {
            "providers": [
                {
                    "id": "loc",
                    "base_url": "http://localhost:8000/v1",
                    "auth": {"type": "none"},
                    "api_key": "should-ignore",
                }
            ],
            "models": [],
        }
    )
    assert cfg_none.providers["loc"].auth.token == ""

    for bad_provider in (
        {"id": "p", "base_url": "http://x", "timeout_ms": 1.5},
        {"id": "p", "base_url": "http://x", "timeout_ms": True},
    ):
        with pytest.raises(ProviderConfigError):
            parse_config_dict({"providers": [bad_provider], "models": []})

    for bad_model_patch in (
        {"context_window": 100.5},
        {"max_output_tokens": True},
        {"cost_per_million_input": -1.0},
        {"cost_per_million_output": float("nan")},
        {"cost_per_million_input": float("inf")},
        {"cost_per_million_input": True},
    ):
        base_model: dict[str, Any] = {
            "id": "p/m",
            "provider": "p",
            "kind": "chat",
            "api": "openai-completions",
        }
        base_model.update(bad_model_patch)
        with pytest.raises(ProviderConfigError):
            parse_config_dict({"providers": [{"id": "p", "base_url": "http://x"}], "models": [base_model]})


def test_router_init_rejects_flat_kwargs() -> None:
    """验证 LlmRouter 及工厂方法已彻底移除旧扁平构造参数，统一经 RouterOptions 传入。"""
    cfg = LlmKitConfig(providers={}, models={}, slots={})
    with pytest.raises(TypeError):
        LlmRouter(cfg, loop_isolated_clients=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        LlmRouter(cfg, retry_policy=RetryPolicy(max_attempts=1))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        LlmRouter.from_dict({"providers": [], "models": []}, loop_isolated_clients=True)  # type: ignore[call-arg]


def test_capability_registry_strip_version_suffix_flag(tmp_path: Path) -> None:
    """验证 ModelCapabilityRegistry.strip_version_suffix=False 严格禁用 -MMDD 后缀剥离及透传。"""
    exact_row = ModelCapability(
        match="deepseek-v4-flash",
        kind="exact",
        context_window=128_000,
        window_source="explicit",
    )
    reg_default = ModelCapabilityRegistry([exact_row])
    res_stripped = reg_default.resolve("deepseek-v4-flash-0901")
    assert res_stripped.context_window == 128_000
    assert res_stripped.window_source == "explicit"
    assert reg_default.has_window_row("deepseek-v4-flash-0901") is True

    reg_strict = ModelCapabilityRegistry([exact_row], strip_version_suffix=False)
    res_strict = reg_strict.resolve("deepseek-v4-flash-0901")
    assert res_strict.context_window == DEFAULT_CONTEXT_WINDOW
    assert res_strict.window_source is None
    assert reg_strict.has_window_row("deepseek-v4-flash-0901") is False
    assert reg_strict.resolve("deepseek-v4-flash").context_window == 128_000

    # with_overrides 默认继承父注册表开关，亦支持显式覆盖
    inherited = reg_strict.with_overrides([])
    assert inherited.resolve("deepseek-v4-flash-0901").window_source is None
    overridden = reg_strict.with_overrides([], strip_version_suffix=True)
    assert overridden.resolve("deepseek-v4-flash-0901").context_window == 128_000

    cap_file = tmp_path / "strict_caps.json"
    cap_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "capabilities": [
                    {
                        "match": "deepseek-v4-flash",
                        "kind": "exact",
                        "context_window": 128_000,
                        "window_source": "explicit",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    from_file_strict = ModelCapabilityRegistry.from_file(cap_file, strip_version_suffix=False)
    assert from_file_strict.resolve("deepseek-v4-flash-0901").window_source is None
    from_file_default = ModelCapabilityRegistry.from_file(cap_file)
    assert from_file_default.resolve("deepseek-v4-flash-0901").context_window == 128_000
    ov_file_strict = reg_default.with_override_file(cap_file, strip_version_suffix=False)
    assert ov_file_strict.resolve("deepseek-v4-flash-0901").window_source is None


def test_adapters_reexports_systemone_without_default_registration() -> None:
    """验证 adapters 包再导出 SystemOneAdapter 与 register_systemone_adapter 且不默认注册。"""
    import tidaltolabs.agent_llm as top_pkg
    import tidaltolabs.agent_llm.adapters as adapters_pkg
    from tidaltolabs.agent_llm.adapters import (
        SystemOneAdapter as ReExportedAdapter,
    )
    from tidaltolabs.agent_llm.adapters import (
        register_systemone_adapter as re_exported_register,
    )

    assert "SystemOneAdapter" in adapters_pkg.__all__
    assert "register_systemone_adapter" in adapters_pkg.__all__
    assert ReExportedAdapter is SystemOneAdapter
    assert re_exported_register is register_systemone_adapter
    assert "SystemOneAdapter" not in top_pkg.__all__
    assert "register_systemone_adapter" not in top_pkg.__all__

    reg = WireApiRegistry()
    with pytest.raises(UnsupportedWireApiError):
        reg.get_decision("systemone")
