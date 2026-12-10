"""跨供应商无损上下文转换器（Cross-Provider Context Handoff）。

将统一的 `LlmMessage` 历史序列转换为各底层 Wire API 所需的消息格式，
同时支持在同类模型上保持前缀结构稳定以最大化 KV Cache 命中率。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from tidaltolabs.agent_llm.types import LlmMessage, coerce_llm_message


def to_openai_completions_messages(messages: Sequence[LlmMessage | Any]) -> list[dict[str, Any]]:
    """转换为 OpenAI Chat Completions 消息列表。"""
    out: list[dict[str, Any]] = []
    for raw in messages:
        msg = coerce_llm_message(raw)
        if msg.role == "tool":
            for b in msg.blocks:
                if b.type == "tool_result":
                    out.append({
                        "role": "tool",
                        "tool_call_id": b.call_id,
                        "content": b.content,
                    })
            if not any(b.type == "tool_result" for b in msg.blocks):
                out.append({"role": "tool", "content": msg.plain_text()})
            continue

        text_parts: list[str] = []
        content_parts: list[dict[str, Any]] = []
        has_image = False
        tool_calls: list[dict[str, Any]] = []
        thinking_parts: list[str] = []

        for b in msg.blocks:
            if b.type == "text":
                text_parts.append(b.text)
                content_parts.append({"type": "text", "text": b.text})
            elif b.type == "thinking":
                thinking_parts.append(b.thinking)
            elif b.type == "image":
                has_image = True
                url = b.url or (f"data:{b.mime_type};base64,{b.base64}" if b.base64 else "")
                if url:
                    content_parts.append({"type": "image_url", "image_url": {"url": url}})
            elif b.type == "tool_call":
                tool_calls.append({
                    "id": b.call_id,
                    "type": "function",
                    "function": {
                        "name": b.name,
                        "arguments": json.dumps(b.arguments, ensure_ascii=False),
                    },
                })

        item: dict[str, Any] = {"role": msg.role}
        if has_image:
            item["content"] = content_parts
        else:
            joined = "".join(text_parts)
            item["content"] = joined if joined or not tool_calls else ""
        if msg.role == "assistant" and thinking_parts and msg.metadata.get("preserve_thinking"):
            item["reasoning_content"] = "\n".join(thinking_parts)
        if tool_calls:
            item["tool_calls"] = tool_calls
        out.append(item)
    return out


def to_openai_responses_input(messages: Sequence[LlmMessage | Any]) -> tuple[str | None, list[dict[str, Any]]]:
    """转换为 OpenAI Responses API 的 `(instructions, input_items)`。"""
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    for raw in messages:
        msg = coerce_llm_message(raw)
        if msg.role == "system":
            instructions.append(msg.plain_text())
            continue
        if msg.role == "tool":
            for b in msg.blocks:
                if b.type == "tool_result":
                    items.append({
                        "type": "function_call_output",
                        "call_id": b.call_id,
                        "output": b.content,
                    })
            continue

        text = msg.plain_text()
        if text:
            items.append({
                "role": msg.role,
                "content": [{"type": "input_text" if msg.role == "user" else "output_text", "text": text}],
            })
        for b in msg.blocks:
            if b.type == "tool_call":
                items.append({
                    "type": "function_call",
                    "call_id": b.call_id,
                    "name": b.name,
                    "arguments": json.dumps(b.arguments, ensure_ascii=False),
                })
    return ("\n\n".join(instructions) if instructions else None), items


def to_anthropic_messages(
    messages: Sequence[LlmMessage | Any],
    *,
    enable_cache_control: bool = False,
) -> tuple[list[dict[str, Any]] | str | None, list[dict[str, Any]]]:
    """转换为 Anthropic Messages API 的 `(system, messages)`，支持 `cache_control` 断点。"""
    system_texts: list[str] = []
    out: list[dict[str, Any]] = []

    for raw in messages:
        msg = coerce_llm_message(raw)
        if msg.role == "system":
            system_texts.append(msg.plain_text())
            continue

        blocks: list[dict[str, Any]] = []
        if msg.role == "tool":
            for b in msg.blocks:
                if b.type == "tool_result":
                    blocks.append({
                        "type": "tool_result",
                        "tool_use_id": b.call_id,
                        "content": b.content,
                        "is_error": b.is_error,
                    })
            if blocks:
                out.append({"role": "user", "content": blocks})
            continue

        for b in msg.blocks:
            if b.type == "thinking":
                blk: dict[str, Any] = {"type": "thinking", "thinking": b.thinking}
                if b.signature:
                    blk["signature"] = b.signature
                blocks.append(blk)
            elif b.type == "text":
                if b.text:
                    blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_call":
                blocks.append({
                    "type": "tool_use",
                    "id": b.call_id,
                    "name": b.name,
                    "input": b.arguments,
                })
            elif b.type == "image" and b.base64:
                blocks.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": b.mime_type, "data": b.base64},
                })
        if blocks:
            out.append({"role": msg.role, "content": blocks})

    system_payload: list[dict[str, Any]] | str | None = None
    if system_texts:
        joined_sys = "\n\n".join(system_texts)
        if enable_cache_control:
            system_payload = [{"type": "text", "text": joined_sys, "cache_control": {"type": "ephemeral"}}]
        else:
            system_payload = joined_sys
    return system_payload, out


def to_google_genai_contents(
    messages: Sequence[LlmMessage | Any],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """转换为 Google Gemini `generateContent` 的 `(systemInstruction, contents)`。"""
    system_texts: list[str] = []
    contents: list[dict[str, Any]] = []
    for raw in messages:
        msg = coerce_llm_message(raw)
        if msg.role == "system":
            system_texts.append(msg.plain_text())
            continue

        parts: list[dict[str, Any]] = []
        role = "model" if msg.role == "assistant" else "user"
        for b in msg.blocks:
            if b.type == "text" and b.text:
                parts.append({"text": b.text})
            elif b.type == "tool_call":
                parts.append({"functionCall": {"name": b.name, "args": b.arguments}})
            elif b.type == "tool_result":
                parts.append({
                    "functionResponse": {
                        "name": b.name,
                        "response": {"content": b.content, "isError": b.is_error},
                    }
                })
            elif b.type == "image" and b.base64:
                parts.append({"inlineData": {"mimeType": b.mime_type, "data": b.base64}})
        if parts:
            contents.append({"role": role, "parts": parts})

    sys_inst = {"parts": [{"text": "\n\n".join(system_texts)}]} if system_texts else None
    return sys_inst, contents
