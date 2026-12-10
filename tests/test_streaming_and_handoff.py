"""流式 `<think>` 解析、工具拼接及跨供应商上下文转换单元测试。"""

from __future__ import annotations

from tidaltolabs.agent_llm import (
    LlmContentBlock,
    LlmMessage,
    ThinkTagStreamParser,
    ToolCallAccumulator,
    coerce_llm_message,
    split_think_content,
    to_anthropic_messages,
    to_google_genai_contents,
    to_openai_completions_messages,
    to_openai_responses_input,
)


def test_think_tag_stream_parser_across_chunk_splits() -> None:
    """`<think>` 与 `</think>` 被任意切分时仍能精准分离思考流与正文流。"""
    parser = ThinkTagStreamParser()
    chunks = ["<thi", "nk>先分析", "第一步</th", "ink>最终", "结论"]
    events: list[tuple[str, str]] = []
    for ch in chunks:
        events.extend(parser.feed(ch))
    events.extend(parser.flush())

    thinking = "".join(t for k, t in events if k == "thinking")
    content = "".join(t for k, t in events if k == "content")
    assert thinking == "先分析第一步"
    assert content == "最终结论"

    t2, c2 = split_think_content("  <think>推理</think>\n答复内容")
    assert t2 == "推理"
    assert c2 == "答复内容"


def test_tool_call_accumulator() -> None:
    """增量拼接分片 tool_calls 参数并构造有序 ToolCall 元组。"""
    acc = ToolCallAccumulator()
    acc.feed_delta([{"index": 0, "id": "c1", "function": {"name": "get_", "arguments": '{"a":'}}])
    acc.feed_delta([{"index": 0, "function": {"name": "info", "arguments": " 42}"}}])
    acc.feed_delta([{"index": 1, "id": "c2", "function": {"name": "bad", "arguments": "{oops"}}])
    calls = acc.build()
    assert len(calls) == 2
    assert calls[0].name == "get_info"
    assert calls[0].arguments == {"a": 42}
    assert calls[1].arguments == {"_raw": "{oops"}


def test_cross_provider_context_handoff_and_coerce() -> None:
    """同一段 Canonical 对话历史应无损转换为 OpenAI / Responses / Anthropic / Gemini 格式。"""
    history = [
        LlmMessage.text("system", "你是助手"),
        {"role": "user", "content": "查询北京天气"},
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="thinking", thinking="调用工具获取天气", signature="sig1"),
                LlmContentBlock(type="tool_call", call_id="call_1", name="weather", arguments={"city": "北京"}),
            ),
            metadata={"preserve_thinking": True},
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="call_1", name="weather", content="晴 12C"),),
        ),
    ]

    coerced = [coerce_llm_message(m) for m in history]
    assert coerced[1].plain_text() == "查询北京天气"

    oai = to_openai_completions_messages(history)
    assert oai[2]["reasoning_content"] == "调用工具获取天气"
    assert oai[3]["role"] == "tool" and oai[3]["tool_call_id"] == "call_1"

    instr, resp_items = to_openai_responses_input(history)
    assert instr == "你是助手"
    assert any(it.get("type") == "function_call" for it in resp_items)
    assert any(it.get("type") == "function_call_output" for it in resp_items)

    anth_sys, anth_msgs = to_anthropic_messages(history, enable_cache_control=True)
    assert isinstance(anth_sys, list) and anth_sys[0]["cache_control"] == {"type": "ephemeral"}
    assert anth_msgs[1]["content"][0]["type"] == "thinking"
    assert anth_msgs[2]["content"][0]["type"] == "tool_result"

    gem_sys, gem_contents = to_google_genai_contents(history)
    assert gem_sys is not None
    assert gem_contents[1]["parts"][0]["functionCall"]["name"] == "weather"
    assert gem_contents[2]["parts"][0]["functionResponse"]["name"] == "weather"
