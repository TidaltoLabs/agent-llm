"""跨供应商无损上下文转换器（Cross-Provider Context Handoff）。

将统一的 `LlmMessage` 历史序列转换为各底层 Wire API 所需的消息格式，
支持类 `pi-ai` 的跨模型 Thinking 安全降级、工具调用 ID 规范化、多模态投影与不支持模态降级。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from tidaltolabs.agent_llm.capabilities import DEFAULT_CAPABILITY_REGISTRY, normalize_model_name
from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.types import LlmContentBlock, LlmMessage, coerce_llm_message

_VALID_CALL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class HandoffPolicy:
    """跨模型上下文转换语言中性文案策略（宿主可注入本地化模板）。"""

    modality_labels: Mapping[str, str] = field(
        default_factory=lambda: {"image": "image", "audio": "audio", "file": "file"}
    )
    unsupported_modality_template: str = "[Attachment {label}{extra}: unsupported by current model, degraded]"
    unsupported_modality_extra_template: str = " ({filename})"
    artifact_ref_fallback_label: str = "unnamed artifact"
    artifact_ref_template: str = "[Artifact reference: {label} ({kind}{uid_part}{status_part})]"
    empty_message_placeholder: str = "(empty)"


#: 默认语言中性跨模型转换文案策略（英文默认）
DEFAULT_HANDOFF_POLICY = HandoffPolicy()


def _format_artifact_ref_text(block: LlmContentBlock, policy: HandoffPolicy = DEFAULT_HANDOFF_POLICY) -> str:
    """将跨轮次的产物引用块安全降级为结构化文本摘要，避免切换供应商后静默丢失上下文。"""
    label = block.title or block.task_uid or block.filename or policy.artifact_ref_fallback_label
    kind = block.task_type or "async_job"
    uid_part = f", uid={block.task_uid}" if block.task_uid and block.task_uid != label else ""
    status_part = f", status={block.status}" if block.status else ""
    return policy.artifact_ref_template.format(
        label=label,
        kind=kind,
        uid_part=uid_part,
        status_part=status_part,
    )


def _normalize_call_id(raw_id: str, mapping: dict[str, str]) -> str:
    """将跨协议可能含非法字符或超长的 call_id 一致性映射为安全紧凑标识符。"""
    if raw_id and _VALID_CALL_ID_RE.fullmatch(raw_id):
        return raw_id
    if raw_id in mapping:
        return mapping[raw_id]
    digest = hashlib.sha1((raw_id or f"empty_{len(mapping)}").encode("utf-8")).hexdigest()[:16]
    normalized = f"tc_{digest}"
    mapping[raw_id] = normalized
    return normalized


def _degrade_modality_block(block: LlmContentBlock, policy: HandoffPolicy = DEFAULT_HANDOFF_POLICY) -> LlmContentBlock:
    label = policy.modality_labels.get(block.type, block.type)
    extra = (
        policy.unsupported_modality_extra_template.format(filename=block.filename)
        if block.filename
        else ""
    )
    return LlmContentBlock(
        type="text",
        text=policy.unsupported_modality_template.format(label=label, extra=extra),
    )


def prepare_handoff_messages(
    messages: Sequence[LlmMessage | Any],
    *,
    target_model: str = "",
    target_api: str = "",
    source_model: str | None = None,
    supported_modalities: Iterable[str] | None = None,
    unsupported_modality_policy: Literal["degrade_to_text", "drop", "raise"] = "degrade_to_text",
    thinking_policy: Literal["auto", "preserve", "strip", "as_text"] = "auto",
    normalize_tool_call_ids: bool = True,
    handoff_policy: HandoffPolicy | None = None,
) -> list[LlmMessage]:
    """在跨模型 / 跨协议切换前预处理消息序列（类 pi-ai `transformMessages`）。

    处理三类切换兼容性问题：
    1. **Thinking / Signature 切换保护**：同模型保留原生 `thinking` / `redacted_thinking`，跨模型自动剥离或转写；
    2. **多模态降级**：目标模型不支持 `image`/`audio`/`file` 时按策略降级占位、丢弃或报错；
    3. **Tool Call ID 规范化**：将非 `[A-Za-z0-9_-]` 或超长 ID 同步映射，确保配对不破坏。
    """
    policy = handoff_policy or DEFAULT_HANDOFF_POLICY
    eff_modalities: frozenset[str] | None = None
    if supported_modalities is not None:
        eff_modalities = frozenset(supported_modalities)
    elif target_model:
        eff_modalities = DEFAULT_CAPABILITY_REGISTRY.resolve(target_model).input_modalities

    same_model = bool(
        source_model
        and target_model
        and normalize_model_name(source_model) == normalize_model_name(target_model)
    )
    id_map: dict[str, str] = {}
    out: list[LlmMessage] = []

    for raw in messages:
        msg = coerce_llm_message(raw)
        new_blocks: list[LlmContentBlock] = []

        for blk in msg.blocks:
            if blk.type == "thinking":
                if thinking_policy == "strip":
                    continue
                if thinking_policy == "as_text":
                    if blk.thinking:
                        new_blocks.append(LlmContentBlock(type="text", text=f"<thinking>{blk.thinking}</thinking>"))
                    continue
                if thinking_policy == "auto":
                    # 跨模型切换时剥离异构 thinking；切往 Anthropic 若缺 signature 同样剥离防 400
                    if source_model is not None and not same_model:
                        continue
                    if target_api == "anthropic-messages" and not blk.signature:
                        continue
                new_blocks.append(blk)
                continue

            if blk.type == "redacted_thinking":
                if thinking_policy in ("strip", "as_text"):
                    continue
                if thinking_policy == "auto":
                    if not blk.data or target_api != "anthropic-messages":
                        continue
                    if source_model is not None and not same_model:
                        continue
                elif not blk.data:
                    continue
                new_blocks.append(blk)
                continue

            if blk.type in ("image", "audio", "file") and eff_modalities is not None and blk.type not in eff_modalities:
                if unsupported_modality_policy == "raise":
                    raise LlmError(
                        "UNSUPPORTED_MODALITY",
                        f"目标模型 {target_model or target_api or 'unknown'} 不支持模态 {blk.type!r}",
                        status_code=400,
                        retryable=False,
                    )
                if unsupported_modality_policy == "degrade_to_text":
                    new_blocks.append(_degrade_modality_block(blk, policy))
                continue

            if normalize_tool_call_ids and blk.type in ("tool_call", "tool_result"):
                norm_id = _normalize_call_id(blk.call_id, id_map)
                if norm_id != blk.call_id:
                    blk = LlmContentBlock(
                        type=blk.type,
                        text=blk.text,
                        thinking=blk.thinking,
                        signature=blk.signature,
                        data=blk.data,
                        call_id=norm_id,
                        name=blk.name,
                        arguments=blk.arguments,
                        content=blk.content,
                        is_error=blk.is_error,
                        url=blk.url,
                        base64=blk.base64,
                        mime_type=blk.mime_type,
                        filename=blk.filename,
                        audio_format=blk.audio_format,
                        task_uid=blk.task_uid,
                        task_type=blk.task_type,
                        title=blk.title,
                        status=blk.status,
                    )
            new_blocks.append(blk)

        if not new_blocks and msg.role in ("user", "assistant"):
            new_blocks.append(LlmContentBlock(type="text", text=""))
        out_meta = dict(msg.metadata)
        raw_sigs = out_meta.get("thought_signatures")
        if isinstance(raw_sigs, Mapping) and id_map:
            out_meta["thought_signatures"] = {
                str(id_map.get(k, k)): v for k, v in raw_sigs.items()
            }
        out.append(LlmMessage(role=msg.role, blocks=tuple(new_blocks), metadata=out_meta))
    return out


def to_openai_completions_messages(
    messages: Sequence[LlmMessage | Any],
    *,
    use_developer_role: bool = False,
    flatten_text_content_list: bool = False,
    non_null_assistant_content: bool = False,
    include_reasoning_content: bool = False,
    include_tool_result_name: bool = False,
    handoff_policy: HandoffPolicy | None = None,
) -> list[dict[str, Any]]:
    """转换为 OpenAI Chat Completions 消息列表（支持 developer 角色、tool-loop 推理回传与多模态）。"""
    policy = handoff_policy or DEFAULT_HANDOFF_POLICY
    out: list[dict[str, Any]] = []
    for raw in messages:
        msg = coerce_llm_message(raw)
        if msg.role == "tool":
            for b in msg.blocks:
                if b.type == "tool_result":
                    tool_msg: dict[str, Any] = {
                        "role": "tool",
                        "tool_call_id": b.call_id,
                        "content": b.content,
                    }
                    if include_tool_result_name and b.name:
                        tool_msg["name"] = b.name
                    out.append(tool_msg)
            if not any(b.type == "tool_result" for b in msg.blocks):
                out.append({"role": "tool", "content": msg.plain_text()})
            continue

        text_parts: list[str] = []
        content_parts: list[dict[str, Any]] = []
        has_multimodal = False
        tool_calls: list[dict[str, Any]] = []
        thinking_parts: list[str] = []

        for b in msg.blocks:
            if b.type == "text":
                text_parts.append(b.text)
                if b.text:
                    content_parts.append({"type": "text", "text": b.text})
            elif b.type == "thinking":
                thinking_parts.append(b.thinking)
            elif b.type == "image":
                url = b.url or (f"data:{b.mime_type};base64,{b.base64}" if b.base64 else "")
                if url:
                    has_multimodal = True
                    content_parts.append({"type": "image_url", "image_url": {"url": url}})
            elif b.type == "audio":
                if b.base64:
                    has_multimodal = True
                    fmt = b.audio_format or (b.mime_type.split("/", 1)[-1] if "/" in b.mime_type else "wav")
                    content_parts.append({
                        "type": "input_audio",
                        "input_audio": {"data": b.base64, "format": fmt},
                    })
            elif b.type == "file":
                if b.base64 or b.url:
                    has_multimodal = True
                    file_obj: dict[str, Any] = {}
                    if b.filename:
                        file_obj["filename"] = b.filename
                    if b.base64:
                        file_obj["file_data"] = f"data:{b.mime_type};base64,{b.base64}"
                    elif b.url:
                        file_obj["file_url"] = b.url
                    content_parts.append({"type": "file", "file": file_obj})
            elif b.type == "artifact_ref":
                ref_text = _format_artifact_ref_text(b, policy)
                text_parts.append(ref_text)
                content_parts.append({"type": "text", "text": ref_text})
            elif b.type == "tool_call":
                tool_calls.append({
                    "id": b.call_id,
                    "type": "function",
                    "function": {
                        "name": b.name,
                        "arguments": json.dumps(b.arguments, ensure_ascii=False),
                    },
                })

        role_out = "developer" if (use_developer_role and msg.role == "system") else msg.role
        item: dict[str, Any] = {"role": role_out}
        if has_multimodal and not flatten_text_content_list:
            item["content"] = content_parts
        else:
            joined = "".join(text_parts)
            if joined:
                item["content"] = joined
            elif tool_calls and not non_null_assistant_content:
                item["content"] = None
            else:
                item["content"] = ""
        if msg.role == "assistant" and thinking_parts and (
            include_reasoning_content or msg.metadata.get("preserve_thinking")
        ):
            item["reasoning_content"] = "\n".join(thinking_parts)
        if tool_calls:
            item["tool_calls"] = tool_calls
        out.append(item)
    return out


def to_openai_responses_input(
    messages: Sequence[LlmMessage | Any],
    *,
    handoff_policy: HandoffPolicy | None = None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """转换为 OpenAI Responses API 的 `(instructions, input_items)`（支持多模态）。"""
    policy = handoff_policy or DEFAULT_HANDOFF_POLICY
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

        content_items: list[dict[str, Any]] = []
        text_kind = "input_text" if msg.role == "user" else "output_text"
        for b in msg.blocks:
            if b.type == "text" and b.text:
                content_items.append({"type": text_kind, "text": b.text})
            elif b.type == "image" and msg.role == "user":
                url = b.url or (f"data:{b.mime_type};base64,{b.base64}" if b.base64 else "")
                if url:
                    content_items.append({"type": "input_image", "image_url": url})
            elif b.type == "file" and msg.role == "user":
                if b.base64:
                    f_item: dict[str, Any] = {
                        "type": "input_file",
                        "file_data": f"data:{b.mime_type};base64,{b.base64}",
                    }
                    if b.filename:
                        f_item["filename"] = b.filename
                    content_items.append(f_item)
                elif b.url:
                    content_items.append({"type": "input_file", "file_url": b.url})
            elif b.type == "artifact_ref":
                content_items.append({"type": text_kind, "text": _format_artifact_ref_text(b, policy)})
        if content_items:
            items.append({"role": msg.role, "content": content_items})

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
    handoff_policy: HandoffPolicy | None = None,
) -> tuple[list[dict[str, Any]] | str | None, list[dict[str, Any]]]:
    """转换为 Anthropic Messages API 的 `(system, messages)`，支持缓存断点、多模态与 redacted_thinking。"""
    policy = handoff_policy or DEFAULT_HANDOFF_POLICY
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
                if out and out[-1]["role"] == "user" and isinstance(out[-1].get("content"), list):
                    out[-1]["content"].extend(blocks)
                else:
                    out.append({"role": "user", "content": blocks})
            continue

        for b in msg.blocks:
            if b.type == "thinking":
                blk: dict[str, Any] = {"type": "thinking", "thinking": b.thinking}
                if b.signature:
                    blk["signature"] = b.signature
                blocks.append(blk)
            elif b.type == "redacted_thinking":
                if b.data:
                    blocks.append({"type": "redacted_thinking", "data": b.data})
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
            elif b.type == "image":
                if b.base64:
                    blocks.append({
                        "type": "image",
                        "source": {"type": "base64", "media_type": b.mime_type, "data": b.base64},
                    })
                elif b.url:
                    blocks.append({
                        "type": "image",
                        "source": {"type": "url", "url": b.url},
                    })
            elif b.type == "file":
                if b.base64:
                    doc_blk: dict[str, Any] = {
                        "type": "document",
                        "source": {"type": "base64", "media_type": b.mime_type, "data": b.base64},
                    }
                    if b.filename:
                        doc_blk["title"] = b.filename
                    blocks.append(doc_blk)
                elif b.url:
                    blocks.append({
                        "type": "document",
                        "source": {"type": "url", "url": b.url},
                    })
            elif b.type == "artifact_ref":
                blocks.append({"type": "text", "text": _format_artifact_ref_text(b, policy)})
        if not blocks and msg.role == "assistant":
            blocks.append({"type": "text", "text": policy.empty_message_placeholder})
        if blocks:
            if out and out[-1]["role"] == msg.role and isinstance(out[-1].get("content"), list):
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": msg.role, "content": blocks})

    system_payload: list[dict[str, Any]] | str | None = None
    if system_texts:
        joined_sys = "\n\n".join(system_texts)
        if enable_cache_control:
            system_payload = [{"type": "text", "text": joined_sys, "cache_control": {"type": "ephemeral"}}]
        else:
            system_payload = joined_sys
    if enable_cache_control and out:
        last_content = out[-1].get("content")
        if isinstance(last_content, list):
            for blk in reversed(last_content):
                if isinstance(blk, dict) and blk.get("type") not in ("thinking", "redacted_thinking"):
                    blk["cache_control"] = {"type": "ephemeral"}
                    break
    return system_payload, out


def to_google_genai_contents(
    messages: Sequence[LlmMessage | Any],
    *,
    include_thought_parts: bool = False,
    handoff_policy: HandoffPolicy | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """转换为 Google Gemini `generateContent` 格式（支持多模态、thoughtSignature 与 call_id 反查）。"""
    policy = handoff_policy or DEFAULT_HANDOFF_POLICY
    system_texts: list[str] = []
    contents: list[dict[str, Any]] = []
    call_id_to_name: dict[str, str] = {}
    for raw in messages:
        msg = coerce_llm_message(raw)
        if msg.role == "system":
            system_texts.append(msg.plain_text())
            continue

        thought_sigs = msg.metadata.get("thought_signatures")
        sig_map = thought_sigs if isinstance(thought_sigs, dict) else {}
        allow_thoughts = include_thought_parts or str(msg.metadata.get("source_api") or "") == "google-genai"
        parts: list[dict[str, Any]] = []
        role = "model" if msg.role == "assistant" else "user"
        for b in msg.blocks:
            if b.type == "text" and b.text:
                parts.append({"text": b.text})
            elif b.type == "thinking" and allow_thoughts and (b.thinking or b.signature):
                t_part: dict[str, Any] = {"text": b.thinking, "thought": True}
                if b.signature:
                    t_part["thoughtSignature"] = b.signature
                parts.append(t_part)
            elif b.type == "tool_call":
                if b.call_id and b.name:
                    call_id_to_name[b.call_id] = b.name
                part: dict[str, Any] = {"functionCall": {"name": b.name, "args": b.arguments}}
                sig = b.signature or sig_map.get(b.call_id)
                if isinstance(sig, str) and sig:
                    part["thoughtSignature"] = sig
                parts.append(part)
            elif b.type == "tool_result":
                fn_name = b.name or call_id_to_name.get(b.call_id) or "tool"
                fn_resp: dict[str, Any] = {
                    "name": fn_name,
                    "response": {"content": b.content, "isError": b.is_error},
                }
                if b.call_id:
                    fn_resp["id"] = b.call_id
                parts.append({"functionResponse": fn_resp})
            elif b.type in ("image", "audio", "file"):
                if b.base64:
                    parts.append({"inlineData": {"mimeType": b.mime_type, "data": b.base64}})
                elif b.url:
                    parts.append({"fileData": {"mimeType": b.mime_type, "fileUri": b.url}})
            elif b.type == "artifact_ref":
                parts.append({"text": _format_artifact_ref_text(b, policy)})
        if parts:
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": parts})

    sys_inst = {"parts": [{"text": "\n\n".join(system_texts)}]} if system_texts else None
    return sys_inst, contents
