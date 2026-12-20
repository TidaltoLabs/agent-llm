"""基于 Hypothesis 的属性模糊测试：覆盖 coerce_llm_message、四大转换器与流式解析器。"""

from __future__ import annotations

import json
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tidaltolabs.agent_llm import (
    HandoffPolicy,
    LlmContentBlock,
    LlmMessage,
    ThinkTagStreamParser,
    ToolCallAccumulator,
    coerce_llm_message,
    to_anthropic_messages,
    to_google_genai_contents,
    to_openai_completions_messages,
    to_openai_responses_input,
)

_SAFE_TEXT = st.text(max_size=40)
_ROLE = st.sampled_from(["system", "user", "assistant", "tool"])


@st.composite
def _content_blocks(draw: st.DrawFn) -> LlmContentBlock:
    btype = draw(
        st.sampled_from(
            [
                "text",
                "thinking",
                "redacted_thinking",
                "tool_call",
                "tool_result",
                "image",
                "audio",
                "file",
                "artifact_ref",
            ]
        )
    )
    if btype == "text":
        return LlmContentBlock(type="text", text=draw(_SAFE_TEXT))
    if btype == "thinking":
        return LlmContentBlock(
            type="thinking",
            thinking=draw(_SAFE_TEXT),
            signature=draw(st.one_of(st.none(), _SAFE_TEXT)),
        )
    if btype == "redacted_thinking":
        return LlmContentBlock(type="redacted_thinking", data=draw(_SAFE_TEXT))
    if btype == "tool_call":
        return LlmContentBlock(
            type="tool_call",
            call_id=draw(_SAFE_TEXT),
            name=draw(_SAFE_TEXT),
            arguments=draw(st.dictionaries(st.text(min_size=1, max_size=8), st.integers(-10, 10), max_size=3)),
        )
    if btype == "tool_result":
        return LlmContentBlock(
            type="tool_result",
            call_id=draw(_SAFE_TEXT),
            name=draw(_SAFE_TEXT),
            content=draw(_SAFE_TEXT),
            is_error=draw(st.booleans()),
        )
    if btype in ("image", "audio", "file"):
        return LlmContentBlock(
            type=btype,  # type: ignore[arg-type]
            url=draw(st.one_of(st.none(), st.just("https://example.com/a.bin"))),
            base64=draw(st.one_of(st.none(), st.just("AA=="))),
            mime_type=draw(st.sampled_from(["image/png", "audio/wav", "application/pdf"])),
            filename=draw(st.one_of(st.none(), st.text(min_size=1, max_size=12))),
            audio_format=draw(st.one_of(st.none(), st.sampled_from(["wav", "mp3"]))),
        )
    return LlmContentBlock(
        type="artifact_ref",
        task_uid=draw(_SAFE_TEXT),
        task_type=draw(_SAFE_TEXT),
        title=draw(_SAFE_TEXT),
        status=draw(_SAFE_TEXT),
    )


_MESSAGES = st.lists(
    st.builds(
        LlmMessage,
        role=_ROLE,
        blocks=st.lists(_content_blocks(), max_size=4).map(tuple),
    ),
    max_size=6,
)


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(messages=_MESSAGES, flatten=st.booleans(), locale=st.sampled_from(["en", "zh"]))
def test_property_four_converters_never_crash_and_json_serializable(
    messages: list[LlmMessage],
    flatten: bool,
    locale: str,
) -> None:
    """任意随机合法 LlmMessage 序列经四套转换器均不崩溃、可 JSON 序列化且保持 coerce 幂等。"""
    policy = HandoffPolicy.for_locale(locale)  # type: ignore[arg-type]

    for msg in messages:
        assert coerce_llm_message(msg) == msg

    oai = to_openai_completions_messages(messages, flatten_text_content_list=flatten, handoff_policy=policy)
    resp_sys, resp_items = to_openai_responses_input(messages, handoff_policy=policy)
    anth_sys, anth_msgs = to_anthropic_messages(messages, enable_cache_control=flatten, handoff_policy=policy)
    gem_sys, gem_contents = to_google_genai_contents(messages, include_thought_parts=flatten, handoff_policy=policy)

    # 全部输出必须可被标准 JSON 序列化
    json.dumps(oai, ensure_ascii=False)
    json.dumps([resp_sys, resp_items], ensure_ascii=False)
    json.dumps([anth_sys, anth_msgs], ensure_ascii=False)
    json.dumps([gem_sys, gem_contents], ensure_ascii=False)

    # 校验 flatten=True 时不会丢失非 tool 消息中的有效多模态块（tool 含多个 tool_result 会拆条，故按总量比对）
    if flatten:
        expected_multimodal_msgs = sum(
            1
            for msg in messages
            if msg.role != "tool"
            and any(
                (b.type == "image" and (b.url or b.base64))
                or (b.type == "audio" and b.base64)
                or (b.type == "file" and (b.url or b.base64))
                for b in msg.blocks
            )
        )
        actual_multimodal_msgs = sum(1 for item in oai if isinstance(item.get("content"), list))
        assert actual_multimodal_msgs == expected_multimodal_msgs


@settings(max_examples=80, deadline=None)
@given(
    role=_ROLE,
    content=st.one_of(
        _SAFE_TEXT,
        st.lists(
            st.one_of(
                st.fixed_dictionaries({"type": st.just("text"), "text": _SAFE_TEXT}),
                st.fixed_dictionaries({"type": st.just("image_url"), "image_url": st.just({"url": "https://a/b.png"})}),
            ),
            max_size=3,
        ),
    ),
)
def test_property_coerce_llm_message_dict_roundtrip(role: str, content: Any) -> None:
    """随机 OpenAI 风格消息字典经 coerce_llm_message 归一化后保持合法角色与幂等性。"""
    raw = {"role": role, "content": content}
    msg = coerce_llm_message(raw)
    assert msg.role == role
    assert coerce_llm_message(msg) == msg


@settings(max_examples=100, deadline=None)
@given(
    text=st.text(alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")), max_size=50).flatmap(
        lambda s: st.just(s)
    ),
    split_points=st.lists(st.integers(min_value=0, max_value=80), max_size=10),
    wrap_think=st.booleans(),
)
def test_property_think_tag_stream_parser_chunk_invariance(
    text: str,
    split_points: list[int],
    wrap_think: bool,
) -> None:
    """无论输入被任意位置切分为多少分片，ThinkTagStreamParser 输出拼接结果与一次性喂入完全一致。"""
    payload = f"<think>{text}</think>{text}" if wrap_think else text
    full_parser = ThinkTagStreamParser()
    full_events = full_parser.feed(payload) + full_parser.flush()
    full_thinking = "".join(c for k, c in full_events if k == "thinking")
    full_content = "".join(c for k, c in full_events if k == "content")

    cuts = sorted({p for p in split_points if 0 < p < len(payload)})
    chunks: list[str] = []
    prev = 0
    for cut in cuts:
        chunks.append(payload[prev:cut])
        prev = cut
    chunks.append(payload[prev:])

    split_parser = ThinkTagStreamParser()
    split_events: list[tuple[str, str]] = []
    for ch in chunks:
        split_events.extend(split_parser.feed(ch))
    split_events.extend(split_parser.flush())

    split_thinking = "".join(c for k, c in split_events if k == "thinking")
    split_content = "".join(c for k, c in split_events if k == "content")
    assert split_thinking == full_thinking
    assert split_content == full_content


@settings(max_examples=80, deadline=None)
@given(
    deltas=st.lists(
        st.fixed_dictionaries(
            {
                "index": st.one_of(st.integers(0, 3), st.none()),
                "id": st.one_of(st.just(""), st.sampled_from(["c1", "c2", "c3"])),
                "function": st.fixed_dictionaries(
                    {
                        "name": st.one_of(st.just(""), st.sampled_from(["get_", "weather", "search"])),
                        "arguments": st.sampled_from(["", "{", '"a": 1}', "bad", '{"k": 2}']),
                    }
                ),
            }
        ),
        max_size=12,
    )
)
def test_property_tool_call_accumulator_never_crashes(deltas: list[dict[str, Any]]) -> None:
    """随机组合的流式 tool_calls 增量经 ToolCallAccumulator 聚合后永不崩溃且产出合法 ToolCall 元组。"""
    acc = ToolCallAccumulator()
    for d in deltas:
        acc.feed_delta([d])
    built = acc.build()
    for call in built:
        assert isinstance(call.id, str) and call.id
        assert isinstance(call.name, str)
        assert isinstance(call.arguments, dict)
        assert isinstance(call.raw_arguments, str)
