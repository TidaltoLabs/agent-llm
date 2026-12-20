"""M10（1.0.0b5）模型适配与五步统一请求装配层四层验证测试集。

覆盖：
1. 单元测试：网关预设检测与构造、四层能力叠加（严守 C21）、终点原因归一化、消息往返与分级参数策略；
2. 集成矩阵：四大 Wire API（OpenAI Completions / Responses / Anthropic / Google）主流模型装配与解析；
3. 端到端链路：多轮切模保护、同模型工具循环推理保真、Router `explain_model` / `assemble_chat_request` 自证；
4. 故障注入：流式传输中断（StreamError）、非法响应 JSON、流式非 2xx 异步错误体读取、`unsupported_param_policy="raise"`。
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from tidaltolabs.agent_llm import (
    DEFAULT_CAPABILITY_REGISTRY,
    DEFAULT_PRESET_REGISTRY,
    AnthropicMessagesAdapter,
    AuthConfig,
    ChatOptions,
    ChatResponse,
    ChatWireAdapter,
    GoogleGenAiAdapter,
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
    ProviderConfigError,
    ProviderPreset,
    ProviderPresetRegistry,
    RequestTransformRegistry,
    RouterOptions,
    SlotBinding,
    TokenUsage,
    ToolCall,
    TransformContext,
    assemble_chat_request,
    normalize_finish_reason,
    parse_config_dict,
    to_anthropic_messages,
    to_openai_completions_messages,
)

_SAMPLE_TOOL = {
    "type": "function",
    "function": {
        "name": "query_sales",
        "description": "查询季度销售额",
        "parameters": {
            "type": "object",
            "properties": {"quarter": {"type": "string"}},
            "required": ["quarter"],
        },
    },
}

_SECOND_TOOL = {
    "type": "function",
    "function": {
        "name": "send_mail",
        "description": "发送汇报邮件",
        "parameters": {"type": "object", "properties": {"to": {"type": "string"}}},
    },
}


# ==============================================================================
# 1. 单元测试：网关预设、四层解析、终点原因归一化、分级参数治理
# ==============================================================================


def test_provider_preset_registry_detect_from_preset_and_config_dict() -> None:
    """验证 16 个内置预设自动识别、`from_preset()` 与 `parse_config_dict` 默认补齐。"""
    presets = DEFAULT_PRESET_REGISTRY.list_presets()
    assert len(presets) >= 16

    expected_urls = {
        "https://api.openai.com/v1": "openai",
        "https://api.anthropic.com": "anthropic",
        "https://generativelanguage.googleapis.com/v1beta": "google",
        "https://openrouter.ai/api/v1": "openrouter",
        "https://demo-res.openai.azure.com": "azure",
        "https://demo-res.cognitiveservices.azure.com": "azure",
        "http://127.0.0.1:11434/v1": "ollama",
        "https://api.deepseek.com/v1": "deepseek",
        "https://dashscope.aliyuncs.com/compatible-mode/v1": "dashscope",
        "https://coding.dashscope.aliyuncs.com/v1": "dashscope",
        "https://open.bigmodel.cn/api/paas/v4": "zhipu",
        "https://api.z.ai/api/paas/v4": "zhipu",
        "https://api.moonshot.cn/v1": "moonshot",
        "https://api.kimi.com/coding/v1": "moonshot",
        "https://api.minimaxi.com/v1": "minimax",
        "https://ark.cn-beijing.volces.com/api/v3": "volcengine",
        "https://api.siliconflow.cn/v1": "siliconflow",
        "https://custom-intranet.local/v1": "generic",
    }
    for url, expected_id in expected_urls.items():
        p = ProviderConfig(id="test", base_url=url)
        assert DEFAULT_PRESET_REGISTRY.detect(p).id == expected_id

    # 显式 preset 优先级高于 base_url 特征（例如代理网关转发 Anthropic）
    proxied = ProviderConfig.from_preset("anthropic", api_key="sk-ant-demo", base_url="https://proxy.corp/ant")
    assert proxied.preset == "anthropic"
    assert proxied.auth.type == "header"
    assert proxied.auth.header_name == "x-api-key"
    assert proxied.default_headers.get("anthropic-version") == "2023-06-01"
    assert DEFAULT_PRESET_REGISTRY.detect(proxied).id == "anthropic"

    # parse_config_dict 支持省略 base_url 与 auth 时从 preset 自动补齐
    cfg = parse_config_dict({
        "providers": {
            "ds": {"preset": "deepseek", "api_key": "sk-ds"},
            "local_ollama": {"preset": "ollama"},
        },
        "models": {
            "ds/r1": {
                "provider": "ds",
                "model_name": "deepseek-reasoner",
                "kind": "chat",
                "api": "openai-completions",
            },
            "ol/qwen": {
                "provider": "local_ollama",
                "model_name": "qwen3-32b",
                "kind": "chat",
                "api": "openai-completions",
            },
        },
    })
    assert cfg.providers["ds"].base_url == "https://api.deepseek.com/v1"
    assert cfg.providers["ds"].auth.token == "sk-ds"
    assert cfg.providers["local_ollama"].auth.type == "none"

    # 自定义预设扩展与未知 preset 回落 generic
    reg = ProviderPresetRegistry()
    reg.register(ProviderPreset(id="corp_gw", display_name="Corp Gateway", url_patterns=(r"://gw\.corp\.internal",)))
    assert reg.detect(ProviderConfig(id="g", base_url="https://gw.corp.internal/v1")).id == "corp_gw"
    assert reg.detect(ProviderConfig(id="u", base_url="https://x.local", preset="not-exist")).id == "generic"


def test_four_layer_capability_resolution_and_c21_guard() -> None:
    """验证四层能力叠加顺序、C21 Qwen 契约坚守与未知模型保守 32K 兜底。"""
    # 1. C21 坚守：通用 qwen 与 vllm qwen 保持 qwen_chat_template + reasoning_content
    qwen_gen = DEFAULT_CAPABILITY_REGISTRY.resolve("Qwen/qwen3-32b", api="openai-completions")
    assert qwen_gen.thinking_toggle == "qwen_chat_template"
    assert qwen_gen.reasoning_field == "reasoning_content"
    assert qwen_gen.reasoning_fallback_into_content is False
    assert qwen_gen.context_window == 128_000

    # 2. Layer 3 特化：同一 qwen3-32b 在 dashscope 预设下升级为 dashscope 原生思考控制，但继承窗口 128K
    qwen_ds = DEFAULT_CAPABILITY_REGISTRY.resolve(
        "qwen3-32b",
        provider_preset="dashscope",
        preset_compat=DEFAULT_PRESET_REGISTRY.get("dashscope").default_compat,  # type: ignore[union-attr]
        api="openai-completions",
    )
    assert qwen_ds.thinking_toggle == "dashscope"
    assert qwen_ds.reasoning_field == "reasoning_content"
    assert qwen_ds.context_window == 128_000
    assert qwen_ds.compat.get("drop_cache_control") is False

    # 3. Layer 4 ModelSpec.compat 最高优先级覆盖
    qwen_override = DEFAULT_CAPABILITY_REGISTRY.resolve(
        "qwen3-32b",
        provider_preset="dashscope",
        model_compat={"thinking_control": "openai_effort", "reasoning_fallback_into_content": True},
        api="openai-completions",
    )
    assert qwen_override.thinking_toggle == "openai_effort"
    assert qwen_override.reasoning_fallback_into_content is True

    # 4. 未知私有模型保守兜底：窗口 32_000，无私有字段猜测
    unknown = DEFAULT_CAPABILITY_REGISTRY.resolve("corp/private-model-alpha-9b", api="openai-completions")
    assert unknown.context_window == 32_000
    assert unknown.thinking_toggle == "none"
    assert unknown.reasoning_field == "both"

    # 5. (provider_preset, kind, match) 唯一键注册验证与 with_overrides 隔离性
    custom_reg = ModelCapabilityRegistry().with_overrides([
        ModelCapability(
            match="qwen3-32b",
            kind="exact",
            provider_preset="dashscope",
            context_window=64_000,
        ),
    ])
    assert custom_reg.resolve("qwen3-32b", provider_preset="dashscope").context_window == 64_000
    # 未指定 preset 的通用 qwen3-32b 不受 dashscope 特化行污染
    assert custom_reg.resolve("qwen3-32b").context_window == 128_000
    assert DEFAULT_CAPABILITY_REGISTRY.resolve("qwen3-32b", provider_preset="dashscope").context_window == 128_000


def test_normalized_finish_reason_and_response_to_assistant_message() -> None:
    """验证跨协议终点原因归一化与 ChatResponse.to_assistant_message() 元数据保真。"""
    assert normalize_finish_reason("stop") == "stop"
    assert normalize_finish_reason("length") == "length"
    assert normalize_finish_reason("tool_calls") == "tool_calls"
    assert normalize_finish_reason("content_filter") == "content_filter"

    assert normalize_finish_reason("end_turn") == "stop"
    assert normalize_finish_reason("max_tokens") == "length"
    assert normalize_finish_reason("tool_use") == "tool_calls"
    assert normalize_finish_reason("refusal") == "content_filter"

    assert normalize_finish_reason("STOP") == "stop"
    assert normalize_finish_reason("MAX_TOKENS") == "length"
    assert normalize_finish_reason("SAFETY") == "content_filter"
    assert normalize_finish_reason("weird_vendor_stop") == "unknown"

    resp = ChatResponse(
        content="分析完成",
        thinking="逐步推理记录",
        thinking_signature="sig_ant_001",
        thought_signatures={"call_g1": "g_sig_xyz"},
        tool_calls=(ToolCall(id="call_g1", name="query_sales", arguments={"quarter": "Q1"}),),
        finish_reason="tool_use",
        model="claude-sonnet-4-5",
        api="anthropic-messages",
        usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150, reasoning_tokens=20),
    )
    assert resp.normalized_finish_reason == "tool_calls"
    msg = resp.to_assistant_message()
    assert msg.role == "assistant"
    assert msg.metadata["source_model"] == "claude-sonnet-4-5"
    assert msg.metadata["source_api"] == "anthropic-messages"
    assert msg.metadata["thought_signatures"] == {"call_g1": "g_sig_xyz"}
    assert [b.type for b in msg.blocks] == ["thinking", "text", "tool_call"]
    assert msg.blocks[0].signature == "sig_ant_001"
    assert msg.blocks[2].call_id == "call_g1"


def test_unsupported_param_policy_warn_drop_raise(caplog: pytest.LogCaptureFixture) -> None:
    """验证分级参数治理策略 warn / drop / raise 的可观测行为。"""
    p = ProviderConfig.from_preset("openai", api_key="sk-oa")
    m = ModelSpec(id="oa/gpt-5", provider="openai", model_name="gpt-5", kind="chat", api="openai-completions")
    msgs = [LlmMessage.text("user", "hello")]

    with caplog.at_level(logging.WARNING):
        res_warn = assemble_chat_request(
            provider=p,
            model=m,
            messages=msgs,
            options=ChatOptions(top_k=40, unsupported_param_policy="warn"),
        )
    assert "top_k" not in res_warn.body
    assert "dropped_top_k" in res_warn.diagnostics
    assert any("top_k" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        res_drop = assemble_chat_request(
            provider=p,
            model=m,
            messages=msgs,
            options=ChatOptions(top_k=40, unsupported_param_policy="drop"),
        )
    assert "top_k" not in res_drop.body
    assert "dropped_top_k" in res_drop.diagnostics
    assert not caplog.records

    with pytest.raises(LlmError) as exc_info:
        assemble_chat_request(
            provider=p,
            model=m,
            messages=msgs,
            options=ChatOptions(top_k=40, unsupported_param_policy="raise"),
        )
    assert exc_info.value.error_code == "UNSUPPORTED_PARAM"
    assert exc_info.value.retryable is False


# ==============================================================================
# 2. 协议与主流模型集成矩阵 + 未知模型零污染兜底
# ==============================================================================


def test_openai_completions_mainstream_model_matrix() -> None:
    """覆盖 OpenAI GPT-5/o3、DeepSeek、Qwen、GLM、Kimi、MiniMax、Doubao、OpenRouter、Azure、Ollama 装配差异。"""
    sys_and_user = [LlmMessage.text("system", "你是助手"), LlmMessage.text("user", "统计 Q1")]

    # GPT-5 / o3：developer 角色、max_completion_tokens、reasoning_effort、开启推理时丢弃 temperature 与 top_k
    p_oa = ProviderConfig.from_preset("openai", api_key="sk-oa")
    m_o3 = ModelSpec(id="oa/o3", provider="openai", model_name="o3", kind="chat", api="openai-completions")
    req_o3 = assemble_chat_request(
        provider=p_oa,
        model=m_o3,
        messages=sys_and_user,
        options=ChatOptions(reasoning_effort="high", temperature=0.7, top_p=0.9, presence_penalty=0.5, top_k=30),
    )
    assert req_o3.body["messages"][0]["role"] == "developer"
    assert "max_completion_tokens" in req_o3.body and "max_tokens" not in req_o3.body
    assert req_o3.body["reasoning_effort"] == "high"
    for dropped in ("temperature", "top_p", "presence_penalty", "top_k"):
        assert dropped not in req_o3.body
    assert "dropped_temperature_with_thinking" in req_o3.diagnostics

    # Qwen on vLLM vs DashScope
    p_vllm = ProviderConfig.from_preset("vllm")
    m_qw_vllm = ModelSpec(
        id="vllm/qwen3", provider="vllm", model_name="qwen3-32b", kind="chat", api="openai-completions"
    )
    req_vllm = assemble_chat_request(
        provider=p_vllm,
        model=m_qw_vllm,
        messages=sys_and_user,
        options=ChatOptions(enable_thinking=True, thinking_budget_tokens=2048),
    )
    assert req_vllm.body["chat_template_kwargs"] == {"enable_thinking": True}
    assert req_vllm.body["thinking_token_budget"] == 2048

    p_ds_cloud = ProviderConfig.from_preset("dashscope", api_key="sk-ds")
    m_qw_ds = ModelSpec(
        id="ds/qwen3", provider="dashscope", model_name="qwen3-32b", kind="chat", api="openai-completions"
    )
    req_ds = assemble_chat_request(
        provider=p_ds_cloud,
        model=m_qw_ds,
        messages=sys_and_user,
        options=ChatOptions(enable_thinking=True, thinking_budget_tokens=1500),
    )
    assert req_ds.body["enable_thinking"] is True
    assert req_ds.body["thinking_budget"] == 1500
    assert "chat_template_kwargs" not in req_ds.body

    # DeepSeek R1/V3.2：thinking dict + 扁平化 content + 工具循环保留 reasoning_content
    p_deepseek = ProviderConfig.from_preset("deepseek", api_key="sk-dsk")
    m_dsr = ModelSpec(
        id="dsk/r1", provider="deepseek", model_name="deepseek-reasoner", kind="chat", api="openai-completions"
    )
    loop_msgs = [
        LlmMessage.text("user", "查 Q1"),
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="thinking", thinking="我需要调用查询工具"),
                LlmContentBlock(type="tool_call", call_id="c1", name="query_sales", arguments={"quarter": "Q1"}),
            ),
            metadata={"source_model": "deepseek-reasoner", "source_api": "openai-completions"},
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c1", name="query_sales", content="100万"),),
        ),
    ]
    req_dsk = assemble_chat_request(
        provider=p_deepseek,
        model=m_dsr,
        messages=loop_msgs,
        tools=[_SAMPLE_TOOL],
        options=ChatOptions(enable_thinking=True),
    )
    assert req_dsk.body["thinking"] == {"type": "enabled"}
    assert req_dsk.body["messages"][1]["reasoning_content"] == "我需要调用查询工具"
    assert isinstance(req_dsk.body["messages"][0]["content"], str)

    # Zhipu GLM-5：temperature 钳制 >= 0.01、tool_stream、以及 thinking_cannot_disable 微钩子回落
    p_zhipu = ProviderConfig.from_preset("zhipu", api_key="sk-zhipu")
    m_glm5 = ModelSpec(id="z/glm5", provider="zhipu", model_name="glm-5", kind="chat", api="openai-completions")
    req_glm = assemble_chat_request(
        provider=p_zhipu,
        model=m_glm5,
        messages=sys_and_user,
        tools=[_SAMPLE_TOOL],
        options=ChatOptions(enable_thinking=False, temperature=0.0, clear_thinking=True),
        stream=True,
    )
    assert req_glm.body["temperature"] == pytest.approx(0.01)
    assert req_glm.body["tool_stream"] is True
    assert req_glm.body["thinking"] == {"type": "enabled"}
    assert req_glm.body["reasoning_effort"] == "low"
    assert "glm_thinking_cannot_disable:fallback_to_low" in req_glm.diagnostics

    # Moonshot Kimi-K2-Thinking：指定 tool_choice 触发 kimi_named_tool_choice 微钩子
    p_kimi = ProviderConfig.from_preset("moonshot", api_key="sk-kimi")
    m_kimi = ModelSpec(
        id="kimi/k2", provider="moonshot", model_name="kimi-k2-thinking", kind="chat", api="openai-completions"
    )
    req_kimi = assemble_chat_request(
        provider=p_kimi,
        model=m_kimi,
        messages=sys_and_user,
        tools=[_SAMPLE_TOOL, _SECOND_TOOL],
        options=ChatOptions(tool_choice={"type": "function", "function": {"name": "query_sales"}}),
    )
    assert req_kimi.body["tool_choice"] == "required"
    assert len(req_kimi.body["tools"]) == 1
    assert req_kimi.body["tools"][0]["function"]["name"] == "query_sales"
    assert "rewrote_kimi_named_tool_choice:query_sales->required" in req_kimi.diagnostics

    # MiniMax / Volcengine / OpenRouter / Ollama
    req_mm = assemble_chat_request(
        provider=ProviderConfig.from_preset("minimax", api_key="sk-mm"),
        model=ModelSpec(id="mm/m2", provider="minimax", model_name="minimax-m2", kind="chat", api="openai-completions"),
        messages=sys_and_user,
        options=ChatOptions(enable_thinking=True, temperature=0.0),
    )
    assert req_mm.body["reasoning_split"] is True
    assert req_mm.body["temperature"] == pytest.approx(0.01)

    req_volc = assemble_chat_request(
        provider=ProviderConfig.from_preset("volcengine", api_key="sk-v"),
        model=ModelSpec(
            id="v/db", provider="volcengine", model_name="doubao-seed-1-6", kind="chat", api="openai-completions"
        ),
        messages=sys_and_user,
        options=ChatOptions(enable_thinking=True),
    )
    assert req_volc.body["thinking"] == {"type": "enabled"}

    req_or = assemble_chat_request(
        provider=ProviderConfig.from_preset("openrouter", api_key="sk-or"),
        model=ModelSpec(
            id="or/x", provider="openrouter", model_name="deepseek/deepseek-r1", kind="chat", api="openai-completions"
        ),
        messages=sys_and_user,
        options=ChatOptions(reasoning_effort="medium"),
    )
    assert req_or.body["reasoning"] == {"effort": "medium"}

    req_ol = assemble_chat_request(
        provider=ProviderConfig.from_preset("ollama"),
        model=ModelSpec(id="ol/q", provider="ollama", model_name="llama3.3", kind="chat", api="openai-completions"),
        messages=sys_and_user,
        options=ChatOptions(enable_thinking=True),
    )
    assert req_ol.body["think"] is True

    # Azure：azure_deployment_url 微钩子改写 URL 并加 api-version 与 api-key header
    p_az = ProviderConfig.from_preset(
        "azure",
        api_key="az-key-123",
        base_url="https://demo.openai.azure.com",
        api_version="2025-01-01-preview",
    )
    m_az = ModelSpec(
        id="az/gpt5",
        provider="azure",
        model_name="gpt-5",
        kind="chat",
        api="openai-completions",
        compat={"azure_deployment": "my-gpt5-dep"},
    )
    req_az = assemble_chat_request(provider=p_az, model=m_az, messages=sys_and_user)
    assert req_az.url == "https://demo.openai.azure.com/openai/deployments/my-gpt5-dep/chat/completions"
    assert req_az.params["api-version"] == "2025-01-01-preview"
    assert req_az.headers["api-key"] == "az-key-123"


def test_unknown_model_zero_pollution_fallback_across_four_apis() -> None:
    """未知/私有模型在四大 Wire API 下均不得注入厂商私有键，只走对应协议标准组装。"""
    msgs = [LlmMessage.text("user", "hi")]
    opts = ChatOptions(temperature=0.6, max_tokens=512, enable_thinking=True)

    for api in ("openai-completions", "openai-responses", "anthropic-messages", "google-genai"):
        p = ProviderConfig(id="priv", base_url="https://private-llm.corp.local/v1", auth=AuthConfig(type="none"))
        m = ModelSpec(id=f"priv/{api}", provider="priv", model_name="corp-internal-unknown-9b", kind="chat", api=api)
        req = assemble_chat_request(provider=p, model=m, messages=msgs, options=opts)
        assert req.preset == "generic"
        assert req.resolved_capability is not None
        assert req.resolved_capability.context_window == 32_000
        # 绝不误注私有扩展字段
        for private_key in ("chat_template_kwargs", "reasoning_split", "clear_thinking", "tool_stream"):
            assert private_key not in req.body


@pytest.mark.asyncio
async def test_openai_responses_wire_roundtrip() -> None:
    """验证 OpenAI Responses 的请求组装、reasoning.effort 与非流式推理摘要解析。"""
    # 1. OpenAI Responses：reasoning.effort、output_tokens_details.reasoning_tokens、非流式 reasoning 摘要
    p_oa = ProviderConfig.from_preset("openai", api_key="sk-oa")
    m_resp = ModelSpec(id="oa/o3-resp", provider="openai", model_name="o3", kind="chat", api="openai-responses")
    req_resp = assemble_chat_request(
        provider=p_oa,
        model=m_resp,
        messages=[LlmMessage.text("system", "精简回答"), LlmMessage.text("user", "计算 2+2")],
        tools=[_SAMPLE_TOOL],
        options=ChatOptions(
            reasoning_effort="medium",
            top_k=10,
            stop=["END"],
            response_format={"type": "json_schema", "json_schema": {"name": "calc", "schema": {"type": "object"}}},
            tool_choice={"type": "function", "function": {"name": "query_sales"}},
        ),
    )
    assert req_resp.body["instructions"] == "精简回答"
    assert req_resp.body["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert req_resp.body["text"]["format"]["type"] == "json_schema"
    assert req_resp.body["tool_choice"] == {"type": "function", "name": "query_sales"}
    assert "dropped_top_k" in req_resp.diagnostics and "dropped_stop" in req_resp.diagnostics

    def _resp_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "内部推理摘要"}]},
                    {"type": "message", "content": [{"type": "output_text", "text": "答案是 4"}]},
                ],
                "usage": {
                    "input_tokens": 12,
                    "output_tokens": 20,
                    "total_tokens": 32,
                    "output_tokens_details": {"reasoning_tokens": 9},
                },
            },
        )

    adapter_resp = OpenAiResponsesAdapter()
    async with httpx.AsyncClient(transport=httpx.MockTransport(_resp_handler)) as client:
        out_resp = await adapter_resp.complete(
            client=client,
            provider=p_oa,
            model=m_resp,
            messages=[LlmMessage.text("user", "计算")],
            options=ChatOptions(reasoning_effort="medium"),
        )
    assert out_resp.thinking == "内部推理摘要"
    assert out_resp.content == "答案是 4"
    assert out_resp.usage.reasoning_tokens == 9
    assert out_resp.normalized_finish_reason == "stop"


@pytest.mark.asyncio
async def test_anthropic_messages_wire_roundtrip() -> None:
    """验证 Anthropic Messages 的 thinking 预算抬升、cache_control 与流式 signature_delta 提取。"""
    # 2. Anthropic Messages：thinking 预算自动抬升 max_tokens、cache_control、流式 signature_delta 提取
    p_ant = ProviderConfig.from_preset("anthropic", api_key="sk-ant")
    m_ant = ModelSpec(
        id="ant/sonnet", provider="anthropic", model_name="claude-sonnet-4-5", kind="chat", api="anthropic-messages"
    )
    req_ant = assemble_chat_request(
        provider=p_ant,
        model=m_ant,
        messages=[LlmMessage.text("system", "系统提示"), LlmMessage.text("user", "分析")],
        tools=[_SAMPLE_TOOL],
        options=ChatOptions(
            enable_thinking=True,
            thinking_budget_tokens=4096,
            max_tokens=2048,
            temperature=0.5,
            top_p=0.9,
            response_format={"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
        ),
    )
    assert req_ant.body["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    assert req_ant.body["max_tokens"] == 5120  # 必须大于 thinking_budget_tokens
    assert "temperature" not in req_ant.body and "top_p" not in req_ant.body
    assert req_ant.body["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert req_ant.body["output_config"] == {"format": {"type": "json_schema", "schema": {"type": "object"}}}

    def _sse_ev(ev_type: str, payload: dict[str, Any]) -> str:
        return f"event: {ev_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    sse_ant = "".join([
        _sse_ev(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
        ),
        _sse_ev(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "思考步1"}},
        ),
        _sse_ev(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig_live_88"},
            },
        ),
        _sse_ev("content_block_stop", {"type": "content_block_stop", "index": 0}),
        _sse_ev("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text"}}),
        _sse_ev(
            "content_block_delta",
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "结果"}},
        ),
        _sse_ev(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 18}},
        ),
    ])
    adapter_ant = AnthropicMessagesAdapter()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=sse_ant))
    ) as client:
        chunks = [
            c
            async for c in adapter_ant.stream(
                client=client,
                provider=p_ant,
                model=m_ant,
                messages=[LlmMessage.text("user", "hi")],
                options=ChatOptions(enable_thinking=True),
            )
        ]
    assert "".join(c.delta for c in chunks if c.kind == "thinking_delta") == "思考步1"
    assert "".join(c.delta for c in chunks if c.kind == "content_delta") == "结果"
    assert chunks[-1].thinking_signature == "sig_live_88"
    assert chunks[-1].normalized_finish_reason == "stop"


@pytest.mark.asyncio
async def test_google_genai_wire_roundtrip() -> None:
    """验证 Google GenAI 的 Gemini 3 thinkingLevel、thoughtSignature 往返与 thoughtsTokenCount 提取。"""
    # 3. Google GenAI：Gemini 3 thinkingLevel + thoughtSignature 往返 + thoughtsTokenCount 提取
    p_gg = ProviderConfig.from_preset("google", api_key="g-key")
    m_g3 = ModelSpec(id="gg/g3", provider="google", model_name="gemini-3-flash", kind="chat", api="google-genai")
    req_g3 = assemble_chat_request(
        provider=p_gg,
        model=m_g3,
        messages=[
            LlmMessage.text("user", "调用工具"),
            LlmMessage(
                role="assistant",
                blocks=(
                    LlmContentBlock(type="tool_call", call_id="c1", name="query_sales", arguments={"quarter": "Q1"}),
                ),
                metadata={
                    "source_model": "gemini-3-flash",
                    "source_api": "google-genai",
                    "thought_signatures": {"c1": "gsig_roundtrip_1"},
                },
            ),
            LlmMessage(
                role="tool",
                blocks=(LlmContentBlock(type="tool_result", call_id="c1", name="query_sales", content="OK"),),
            ),
        ],
        tools=[_SAMPLE_TOOL],
        options=ChatOptions(
            reasoning_effort="high",
            response_format={"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
            tool_choice={"type": "function", "function": {"name": "query_sales"}},
        ),
    )
    assert req_g3.body["generationConfig"]["thinkingConfig"] == {"includeThoughts": True, "thinkingLevel": "HIGH"}
    assert req_g3.body["generationConfig"]["responseMimeType"] == "application/json"
    assert req_g3.body["toolConfig"] == {
        "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["query_sales"]}
    }
    assert req_g3.body["contents"][1]["parts"][0]["thoughtSignature"] == "gsig_roundtrip_1"

    def _gg_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"text": "内部构思", "thought": True, "thoughtSignature": "sig_g_99"},
                                {"text": "最终答复"},
                            ]
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 15,
                    "candidatesTokenCount": 25,
                    "totalTokenCount": 40,
                    "thoughtsTokenCount": 12,
                },
            },
        )

    adapter_gg = GoogleGenAiAdapter()
    async with httpx.AsyncClient(transport=httpx.MockTransport(_gg_handler)) as client:
        out_gg = await adapter_gg.complete(
            client=client,
            provider=p_gg,
            model=m_g3,
            messages=[LlmMessage.text("user", "hi")],
        )
    assert out_gg.thinking == "内部构思"
    assert out_gg.content == "最终答复"
    assert out_gg.thinking_signature == "sig_g_99"
    assert out_gg.usage.reasoning_tokens == 12
    assert out_gg.normalized_finish_reason == "stop"


# ==============================================================================
# 3. 端到端多轮切模保护与 Router 干跑诊断
# ==============================================================================


@pytest.mark.asyncio
async def test_e2e_cross_model_switch_protection_and_router_explain() -> None:
    """验证多轮对话切模时剥离跨厂商签名防 400、同模型工具循环保真，以及 explain_model 零网络自证。"""
    seen_requests: list[tuple[str, dict[str, Any]]] = []

    def _router_transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), body))
        if "/messages" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "model": "claude-sonnet-4-5",
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "thinking", "thinking": "Claude 内部推导", "signature": "sig_claude_opaque"},
                        {"type": "tool_use", "id": "tc_1", "name": "query_sales", "input": {"quarter": "Q2"}},
                    ],
                    "usage": {"input_tokens": 20, "output_tokens": 15},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": body.get("model"),
                "choices": [{"message": {"role": "assistant", "content": "汇总完成"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
            },
        )

    cfg = LlmKitConfig(
        providers={
            "ant": ProviderConfig.from_preset("anthropic", api_key="sk-ant-secret", id="ant"),
            "dsk": ProviderConfig.from_preset("deepseek", api_key="sk-dsk-secret", id="dsk"),
            "oa": ProviderConfig.from_preset("openai", api_key="sk-oa-secret", id="oa"),
        },
        models={
            "ant/sonnet": ModelSpec(
                id="ant/sonnet",
                provider="ant",
                model_name="claude-sonnet-4-5",
                kind="chat",
                api="anthropic-messages",
            ),
            "dsk/r1": ModelSpec(
                id="dsk/r1", provider="dsk", model_name="deepseek-reasoner", kind="chat", api="openai-completions"
            ),
            "oa/o3": ModelSpec(id="oa/o3", provider="oa", model_name="o3", kind="chat", api="openai-completions"),
        },
        slots={
            "chat.main": SlotBinding(slot="chat.main", kind="chat", primary="ant/sonnet"),
            "chat.fast": SlotBinding(slot="chat.fast", kind="chat", primary="oa/o3"),
        },
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_router_transport)) as client:
        router = LlmRouter(cfg, options=RouterOptions(http_client=client))

        # 干跑自证：无网络开销、返回规则链且不回显凭据值
        report = router.explain_model("chat.main", options=ChatOptions(enable_thinking=True))
        assert report["is_slot"] is True
        assert report["provider_preset"] == "anthropic"
        assert "authorization" not in str(report).lower()
        assert "sk-ant-secret" not in json.dumps(report, ensure_ascii=False)
        assert "x-api-key" in report["header_keys"]

        # override_slot 与 explain_model / resolve_capability 联动
        with router.override_slot("chat.main", "dsk/r1"):
            over_report = router.explain_model("chat.main")
            assert over_report["model_id"] == "dsk/r1"
            assert over_report["provider_preset"] == "deepseek"
            assert router.resolve_capability("chat.main").context_window == 128_000

        # 第一轮由 Anthropic 产出带 thinking + signature 的工具调用
        history: list[LlmMessage] = [LlmMessage.text("user", "请帮我查 Q2 销售并写总结")]
        r1 = await router.chat("chat.main").complete(
            history,
            tools=[_SAMPLE_TOOL],
            options=ChatOptions(enable_thinking=True),
        )
        asst_msg = r1.to_assistant_message()
        history.append(asst_msg)
        history.append(
            LlmMessage(
                role="tool",
                blocks=(LlmContentBlock(type="tool_result", call_id="tc_1", name="query_sales", content="300万"),),
            )
        )

        # 第二轮切到同模型 Claude 继续工具循环：签名完整保留
        await router.chat_by_model("ant/sonnet").complete(history, tools=[_SAMPLE_TOOL])
        ant_replay_msgs = seen_requests[-1][1]["messages"]
        assert ant_replay_msgs[1]["content"][0] == {
            "type": "thinking",
            "thinking": "Claude 内部推导",
            "signature": "sig_claude_opaque",
        }

        # 第三轮跨模型切换到 DeepSeek：异源 Anthropic thinking 与 signature 必须全部剥离防 400
        await router.chat_by_model("dsk/r1").complete(history, tools=[_SAMPLE_TOOL])
        dsk_msgs = seen_requests[-1][1]["messages"]
        assert "reasoning_content" not in dsk_msgs[1]
        assert "sig_claude_opaque" not in json.dumps(dsk_msgs, ensure_ascii=False)
        assert dsk_msgs[1]["tool_calls"][0]["function"]["name"] == "query_sales"


# ==============================================================================
# 4. 故障注入：StreamError、非法 JSON、流式非 2xx 异步错误体、自定义微钩子
# ==============================================================================


class _BrokenAsyncByteStream(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"data: {}\n\n"
        raise httpx.ReadError("simulated mid-stream reset")


@pytest.mark.asyncio
async def test_fault_injection_stream_error_invalid_json_and_non_2xx() -> None:
    """验证三大新增主协议适配器与自定义 TransformRegistry 对网络断流、非 JSON 与流式非 2xx 的健壮性。"""
    adapters_and_models: list[tuple[ChatWireAdapter, ProviderConfig, ModelSpec]] = [
        (
            OpenAiResponsesAdapter(),
            ProviderConfig.from_preset("openai", api_key="k"),
            ModelSpec(id="m_r", provider="openai", model_name="gpt-5", kind="chat", api="openai-responses"),
        ),
        (
            AnthropicMessagesAdapter(),
            ProviderConfig.from_preset("anthropic", api_key="k"),
            ModelSpec(
                id="m_a", provider="anthropic", model_name="claude-sonnet-4-5", kind="chat", api="anthropic-messages"
            ),
        ),
        (
            GoogleGenAiAdapter(),
            ProviderConfig.from_preset("google", api_key="k"),
            ModelSpec(id="m_g", provider="google", model_name="gemini-2.5-flash", kind="chat", api="google-genai"),
        ),
    ]

    # 1. 非 JSON 响应体 -> LlmError
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="<html>bad gateway</html>"))
    ) as bad_json_client:
        for adapter, provider, model in adapters_and_models:
            with pytest.raises(LlmError) as exc_json:
                await adapter.complete(
                    client=bad_json_client,
                    provider=provider,
                    model=model,
                    messages=[LlmMessage.text("user", "hi")],
                )
            assert exc_json.value.error_code == "LLM_INVALID_JSON"
            assert exc_json.value.status_code == 502

    # 2. 流式中途 StreamError -> LlmError(retryable=True)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, stream=_BrokenAsyncByteStream()))
    ) as stream_err_client:
        for adapter, provider, model in adapters_and_models:
            with pytest.raises(LlmError) as exc_stream:
                async for _ in adapter.stream(
                    client=stream_err_client,
                    provider=provider,
                    model=model,
                    messages=[LlmMessage.text("user", "hi")],
                ):
                    pass
            assert exc_stream.value.retryable is True

    # 3. 流式非 2xx 必须先 await resp.aread() 再抛出含错误摘要的 LlmError
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(429, content=b'{"error":{"message":"rate limit hit"}}')
        )
    ) as err_429_client:
        for adapter, provider, model in adapters_and_models:
            with pytest.raises(LlmError) as exc_429:
                async for _ in adapter.stream(
                    client=err_429_client,
                    provider=provider,
                    model=model,
                    messages=[LlmMessage.text("user", "hi")],
                ):
                    pass
            assert exc_429.value.status_code == 429
            assert "rate limit hit" in str(exc_429.value)

    # 4. 自定义 RequestTransformRegistry 微钩子注册与命中
    custom_tr = RequestTransformRegistry()

    def _corp_header_hook(
        ctx: TransformContext,
        url: str,
        headers: dict[str, str],
        params: dict[str, str],
        body: dict[str, Any],
        diagnostics: list[str],
    ) -> str:
        del ctx, params
        headers["X-Corp-Trace"] = "trace-ok"
        body["corp_tag"] = "m10"
        diagnostics.append("corp_hook_applied")
        return url

    custom_tr.register("corp_trace_hook", _corp_header_hook)
    custom_cap = ModelCapabilityRegistry().with_overrides([
        ModelCapability(match="gpt-4o", kind="exact", transform_names=("corp_trace_hook",)),
    ])
    req = assemble_chat_request(
        provider=ProviderConfig.from_preset("openai", api_key="k"),
        model=ModelSpec(id="oa/4o", provider="openai", model_name="gpt-4o", kind="chat", api="openai-completions"),
        messages=[LlmMessage.text("user", "hi")],
        capability_registry=custom_cap,
        transform_registry=custom_tr,
    )
    assert req.headers["X-Corp-Trace"] == "trace-ok"
    assert req.body["corp_tag"] == "m10"
    assert "corp_hook_applied" in req.diagnostics


def test_completions_adapter_build_body_compat_and_extra_options() -> None:
    """验证未知自定义模型通过 assemble_chat_request 组装标准请求体与 extra options。"""
    provider = ProviderConfig(id="p", base_url="http://localhost/v1")
    model = ModelSpec(id="m/custom", provider="p", model_name="custom-m", kind="chat", api="openai-completions")
    body = assemble_chat_request(
        provider=provider,
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        tools=[],
        options=ChatOptions(top_k=15),
        stream=False,
    ).body
    assert body["model"] == "custom-m"
    assert body["top_k"] == 15
    assert body["stream"] is False


@pytest.mark.asyncio
async def test_m10_review_fix_regressions() -> None:
    """回归覆盖首轮独立审查全部 1 P1 + 5 P2 修复点。"""
    # P1-1: resolved.max_output_tokens 生效且 Router.resolve_capability / explain_model / assemble 口径一致
    p_dsk = ProviderConfig.from_preset("deepseek", api_key="sk-dsk")
    m_chat = ModelSpec(
        id="dsk/chat", provider="deepseek", model_name="deepseek-chat", kind="chat", api="openai-completions"
    )
    m_over = ModelSpec(
        id="dsk/over",
        provider="deepseek",
        model_name="deepseek-chat",
        kind="chat",
        api="openai-completions",
        context_window=65_536,
        max_output_tokens=4_096,
    )
    router = LlmRouter(
        LlmKitConfig(
            providers={"deepseek": p_dsk},
            models={"dsk/chat": m_chat, "dsk/over": m_over},
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="dsk/chat")},
        )
    )
    exp_default = router.explain_model("chat.main")
    assert exp_default["capability"]["max_output_tokens"] == 8_192
    assert exp_default["request_body"]["max_tokens"] == 8_192

    cap_over = router.resolve_capability("dsk/over", is_slot=False)
    exp_over = router.explain_model("dsk/over")
    assert cap_over.context_window == 65_536
    assert cap_over.max_output_tokens == 4_096
    assert exp_over["capability"]["context_window"] == 65_536
    assert exp_over["request_body"]["max_tokens"] == 4_096

    # P2-1: glm-5 经 OpenRouter/Ollama 调用不触发 zai 微钩子覆盖原生 reasoning/think 键
    req_glm_or = assemble_chat_request(
        provider=ProviderConfig.from_preset("openrouter", api_key="sk-or"),
        model=ModelSpec(
            id="or/glm5", provider="openrouter", model_name="z-ai/glm-5", kind="chat", api="openai-completions"
        ),
        messages=[LlmMessage.text("user", "hi")],
        options=ChatOptions(enable_thinking=False),
    )
    assert req_glm_or.body["reasoning"] == {"enabled": False}
    assert "thinking" not in req_glm_or.body
    assert "glm_thinking_cannot_disable:fallback_to_low" not in req_glm_or.diagnostics

    # P2-2 & P2-4: anthropic-version 自定义不覆盖；单独 thinking_budget_tokens 激活思考；未知 response_format 告警
    p_ant_custom = ProviderConfig.from_preset(
        "anthropic",
        api_key="sk-ant",
        default_headers={"anthropic-version": "2024-10-01"},
    )
    m_ant = ModelSpec(
        id="ant/s", provider="anthropic", model_name="claude-sonnet-4-5", kind="chat", api="anthropic-messages"
    )
    req_ant = assemble_chat_request(
        provider=p_ant_custom,
        model=m_ant,
        messages=[LlmMessage.text("user", "hi")],
        options=ChatOptions(thinking_budget_tokens=2048, response_format={"type": "xml_custom"}),
    )
    assert req_ant.headers["anthropic-version"] == "2024-10-01"
    assert req_ant.body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert "dropped_unsupported_response_format" in req_ant.diagnostics

    # P2-3a: Gemini 流式空文本分片携带 thoughtSignature 仍被捕获
    gg_sse = (
        'data: {"candidates":[{"content":{"parts":[{"text":"","thought":true,"thoughtSignature":"sig_empty_9"}]}}]}\n\n'
        'data: {"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"ok"}]}}]}\n\n'
    )
    adapter_gg = GoogleGenAiAdapter()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=gg_sse))
    ) as client_gg:
        gg_chunks = [
            c
            async for c in adapter_gg.stream(
                client=client_gg,
                provider=ProviderConfig.from_preset("google", api_key="k"),
                model=ModelSpec(
                    id="g", provider="google", model_name="gemini-2.5-flash", kind="chat", api="google-genai"
                ),
                messages=[LlmMessage.text("user", "hi")],
            )
        ]
    assert gg_chunks[-1].thinking_signature == "sig_empty_9"

    # P2-3b: Anthropic 多思考块流式取最后一块签名（与 complete 对齐）
    def _ev(ev: str, body: dict[str, Any]) -> str:
        return f"event: {ev}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n"

    ant_sse = "".join([
        _ev("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}}),
        _ev(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig_0"}},
        ),
        _ev("content_block_start", {"type": "content_block_start", "index": 2, "content_block": {"type": "thinking"}}),
        _ev(
            "content_block_delta",
            {"type": "content_block_delta", "index": 2, "delta": {"type": "signature_delta", "signature": "sig_last"}},
        ),
        _ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
    ])
    adapter_ant = AnthropicMessagesAdapter()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=ant_sse))
    ) as client_ant:
        ant_chunks = [
            c
            async for c in adapter_ant.stream(
                client=client_ant,
                provider=p_ant_custom,
                model=m_ant,
                messages=[LlmMessage.text("user", "hi")],
            )
        ]
    assert ant_chunks[-1].thinking_signature == "sig_last"

    # P2-5: handoff non_null_assistant_content 默认 False 输出 None，True 输出空串；azure 空 base_url 立即拒收
    tool_only_asst = [
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="c1", name="fn", arguments={}),),
        )
    ]
    assert to_openai_completions_messages(tool_only_asst, non_null_assistant_content=False)[0]["content"] is None
    assert to_openai_completions_messages(tool_only_asst, non_null_assistant_content=True)[0]["content"] == ""

    with pytest.raises(ProviderConfigError):
        parse_config_dict({"providers": {"az": {"preset": "azure"}}, "models": {}})


@pytest.mark.asyncio
async def test_m10_deep_review_p1_p2_and_stream_blindspots() -> None:
    """回归验证深度代码审查全部 4 P1 + 5 P2 修复与流式盲区覆盖。"""
    # P1-1: 尾斜杠清洗与 Anthropic /v1 消重
    oa_slash = ProviderConfig(id="oa_s", base_url="https://api.openai.com/v1/", auth=AuthConfig(token="k"))
    req_slash = assemble_chat_request(
        provider=oa_slash,
        model=ModelSpec(id="oa/4o", provider="oa_s", model_name="gpt-4o", kind="chat", api="openai-completions"),
        messages=[LlmMessage.text("user", "hi")],
    )
    assert req_slash.url == "https://api.openai.com/v1/chat/completions"

    ant_v1 = ProviderConfig(id="ant_v1", base_url="https://proxy.corp/anthropic/v1/", auth=AuthConfig(token="k"))
    req_ant_v1 = assemble_chat_request(
        provider=ant_v1,
        model=ModelSpec(
            id="a/c", provider="ant_v1", model_name="claude-sonnet-4-5", kind="chat", api="anthropic-messages"
        ),
        messages=[LlmMessage.text("user", "hi")],
    )
    assert req_ant_v1.url == "https://proxy.corp/anthropic/v1/messages"

    # P1-2: to_anthropic_messages cache_control 跳过末尾 thinking 块
    ant_msgs_in = [
        LlmMessage.text("user", "分析"),
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="text", text="可缓存片段"),
                LlmContentBlock(type="thinking", thinking="思考收尾", signature="sig_1"),
            ),
        ),
    ]
    _, ant_wire = to_anthropic_messages(ant_msgs_in, enable_cache_control=True)
    assert ant_wire[-1]["content"][1]["type"] == "thinking"
    assert "cache_control" not in ant_wire[-1]["content"][1]
    assert ant_wire[-1]["content"][0]["cache_control"] == {"type": "ephemeral"}

    # P1-3: Gemini 文本级 thinking + thoughtSignature 同模型往返保留，异模剥离
    gemini_history = [
        LlmMessage.text("user", "继续"),
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="thinking", thinking="Gemini 思考", signature="gsig_txt_7"),
                LlmContentBlock(type="text", text="初步结论"),
            ),
            metadata={"source_model": "gemini-2.5-flash", "source_api": "google-genai"},
        ),
        LlmMessage.text("user", "展开说明"),
    ]
    req_gg_same = assemble_chat_request(
        provider=ProviderConfig.from_preset("google", api_key="k"),
        model=ModelSpec(id="gg/f", provider="google", model_name="gemini-2.5-flash", kind="chat", api="google-genai"),
        messages=gemini_history,
    )
    assert req_gg_same.body["contents"][1]["parts"][0] == {
        "text": "Gemini 思考",
        "thought": True,
        "thoughtSignature": "gsig_txt_7",
    }

    # P1-4: LlmRouter 动态 override_slot 临时槽位支持直接调用 explain_model / assemble_chat_request
    cfg = LlmKitConfig(
        providers={"oa": ProviderConfig.from_preset("openai", api_key="sk-oa")},
        models={
            "oa/gpt4o": ModelSpec(
                id="oa/gpt4o", provider="oa", model_name="gpt-4o", kind="chat", api="openai-completions"
            ),
        },
        slots={},
    )
    router = LlmRouter(cfg)
    with router.override_slot("chat.temp", "oa/gpt4o"):
        exp_temp = router.explain_model("chat.temp")
        asm_temp = router.assemble_chat_request("chat.temp", [LlmMessage.text("user", "hi")])
        assert exp_temp["is_slot"] is True
        assert exp_temp["model_id"] == "oa/gpt4o"
        assert asm_temp.url == "https://api.openai.com/v1/chat/completions"

    # P2-1 & P2-2 & P2-3: 无来源签名剥离、from_preset("azure") 空地址拒绝、OpenAI 网关硬约束不反转
    unverified_msg = [
        LlmMessage.text("user", "q"),
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="thinking", thinking="未标来源", signature="opaque_sig"),
                LlmContentBlock(type="text", text="答"),
            ),
        ),
        LlmMessage.text("user", "next"),
    ]
    req_unver = assemble_chat_request(
        provider=ProviderConfig.from_preset("anthropic", api_key="k"),
        model=ModelSpec(
            id="ant/s", provider="anthropic", model_name="claude-sonnet-4-5", kind="chat", api="anthropic-messages"
        ),
        messages=unverified_msg,
    )
    assert "stripped_unverified_thinking_signature" in req_unver.diagnostics
    assert "opaque_sig" not in json.dumps(req_unver.body, ensure_ascii=False)

    with pytest.raises(ProviderConfigError):
        ProviderConfig.from_preset("azure", api_key="az-k")

    # 即使自定义通用模型声明 supports_top_k=True，OpenAI 预设通配行仍强制压制 top_k
    custom_reg = ModelCapabilityRegistry().with_overrides([
        ModelCapability(match="gpt-4o", kind="exact", compat={"supports_top_k": True}),
    ])
    req_oa_hard = assemble_chat_request(
        provider=ProviderConfig.from_preset("openai", api_key="k"),
        model=ModelSpec(id="oa/4o", provider="openai", model_name="gpt-4o", kind="chat", api="openai-completions"),
        messages=[LlmMessage.text("user", "hi")],
        options=ChatOptions(top_k=20),
        capability_registry=custom_reg,
    )
    assert "top_k" not in req_oa_hard.body
    assert "dropped_top_k" in req_oa_hard.diagnostics

    # P2-5a: OpenAiResponsesAdapter.stream()（reasoning 摘要 + text + incomplete）
    resp_sse = "".join([
        'data: {"type":"response.reasoning_summary_text.delta","delta":"推理中"}\n\n',
        'data: {"type":"response.output_text.delta","delta":"半截输出"}\n\n',
        'data: {"type":"response.output_item.done","item":{"type":"function_call","call_id":"fc1",'
        '"name":"query_sales","arguments":"{\\"quarter\\":\\"Q3\\"}"}}\n\n',
        'data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"},'
        '"usage":{"input_tokens":10,"output_tokens":30,"output_tokens_details":{"reasoning_tokens":11}}}}\n\n',
    ])
    adapter_resp = OpenAiResponsesAdapter()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=resp_sse))
    ) as c_resp:
        r_chunks = [
            c
            async for c in adapter_resp.stream(
                client=c_resp,
                provider=ProviderConfig.from_preset("openai", api_key="k"),
                model=ModelSpec(id="oa/o3r", provider="openai", model_name="o3", kind="chat", api="openai-responses"),
                messages=[LlmMessage.text("user", "hi")],
            )
        ]
    assert "".join(c.delta for c in r_chunks if c.kind == "thinking_delta") == "推理中"
    assert "".join(c.delta for c in r_chunks if c.kind == "content_delta") == "半截输出"
    assert r_chunks[-1].tool_calls[0].arguments == {"quarter": "Q3"}
    assert r_chunks[-1].finish_reason == "max_output_tokens"
    assert r_chunks[-1].normalized_finish_reason == "length"
    assert r_chunks[-1].usage is not None and r_chunks[-1].usage.reasoning_tokens == 11

    # P2-5b: OpenAiCompletionsAdapter.stream() 提取 reasoning_details 与 reasoning_tokens
    comp_sse = "".join([
        'data: {"choices":[{"delta":{"reasoning_details":[{"text":"步骤A"}]},"finish_reason":null}]}\n\n',
        'data: {"choices":[{"delta":{"content":"答案"},"finish_reason":"stop"}],'
        '"usage":{"prompt_tokens":5,"completion_tokens":8,"total_tokens":13,'
        '"completion_tokens_details":{"reasoning_tokens":4}}}\n\n',
        "data: [DONE]\n\n",
    ])
    adapter_comp = OpenAiCompletionsAdapter()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=comp_sse))
    ) as c_comp:
        c_chunks = [
            c
            async for c in adapter_comp.stream(
                client=c_comp,
                provider=ProviderConfig.from_preset("openrouter", api_key="k"),
                model=ModelSpec(
                    id="or/d",
                    provider="openrouter",
                    model_name="deepseek/deepseek-r1",
                    kind="chat",
                    api="openai-completions",
                ),
                messages=[LlmMessage.text("user", "hi")],
            )
        ]
    assert "".join(c.delta for c in c_chunks if c.kind == "thinking_delta") == "步骤A"
    assert "".join(c.delta for c in c_chunks if c.kind == "content_delta") == "答案"
    assert c_chunks[-1].usage is not None and c_chunks[-1].usage.reasoning_tokens == 4


@pytest.mark.asyncio
async def test_m12_rc_window_resolution_and_public_exports() -> None:
    """M12 RC 清理专项验证：resolve_context_window、WindowSource='explicit'、Routed*Client 公开导出与 disable_retry。"""
    import tidaltolabs.agent_llm as llm_pkg

    for symbol in (
        "RoutedChatClient",
        "RoutedDecisionClient",
        "RoutedEmbeddingClient",
        "RoutedRerankClient",
        "AuthType",
        "MessageRole",
    ):
        assert symbol in llm_pkg.__all__

    for removed in ("ChatCompat", "DecisionCompat", "EmbeddingCompat", "RerankCompat"):
        assert removed not in llm_pkg.__all__
        assert not hasattr(llm_pkg, removed)

    cfg = parse_config_dict(
        {
            "providers": [{"id": "p", "base_url": "https://api.example.com/v1"}],
            "models": [
                {
                    "id": "p/known",
                    "provider": "p",
                    "model_name": "deepseek-chat",
                    "kind": "chat",
                    "api": "openai-completions",
                },
                {
                    "id": "p/unknown",
                    "provider": "p",
                    "model_name": "my-custom-unknown-llm",
                    "kind": "chat",
                    "api": "openai-completions",
                },
                {
                    "id": "p/explicit128",
                    "provider": "p",
                    "model_name": "my-custom-unknown-llm",
                    "kind": "chat",
                    "api": "openai-completions",
                    "context_window": 128_000,
                    "max_output_tokens": 16_384,
                },
            ],
            "slots": {"chat.main": {"kind": "chat", "primary": "p/unknown"}},
        }
    )
    assert cfg.models["p/known"].context_window is None
    assert cfg.models["p/known"].max_output_tokens is None
    assert "context_window" not in cfg.models["p/explicit128"].compat

    router = LlmRouter(cfg)
    cap_unknown = router.resolve_capability("chat.main")
    assert cap_unknown.window_source is None
    assert cap_unknown.context_window == 32_000
    assert router.resolve_context_window("chat.main") == 32_000
    assert router.resolve_context_window("chat.main", default=96_000) == 96_000

    with router.override_slot("chat.main", "p/explicit128"):
        cap_exp = router.resolve_capability("chat.main")
        assert cap_exp.window_source == "explicit"
        assert cap_exp.context_window == 128_000
        assert router.resolve_context_window("chat.main", default=96_000) == 128_000

    assert router.resolve_context_window("p/known", is_slot=False, default=64_000) == 128_000
    assert isinstance(router.chat("chat.main"), llm_pkg.RoutedChatClient)

    # 验证 disable_retry 透传至 RoutedChatClient.complete
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, json={"error": "unavailable"})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router_retry = LlmRouter(
        cfg,
        options=RouterOptions(http_client=http, retry_policy=llm_pkg.RetryPolicy(max_attempts=3)),
    )
    with pytest.raises(LlmError):
        await router_retry.chat("chat.main").complete([LlmMessage.text("user", "hi")], disable_retry=True)
    assert calls == 1
    await http.aclose()
    await router_retry.aclose()
    await router.aclose()
