"""流式思考标签解析、增量工具调用拼接与通用 SSE JSON 行解析器。"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.types import ToolCall

logger = logging.getLogger(__name__)

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"

#: 工具参数 JSON 解析失败时在 ToolCall.arguments 中保留的原文键名
MALFORMED_ARGS_KEYS: tuple[str, ...] = ("_raw",)


def is_malformed_tool_args(arguments: dict[str, Any] | None) -> bool:
    """判断解析后的工具参数字典是否包含畸形 JSON 原文标记。"""
    if not arguments:
        return False
    return any(k in arguments for k in MALFORMED_ARGS_KEYS)


class ThinkTagStreamParser:
    """流式 `<think>...</think>` 与正文分离解析器，兼容跨分片标签截断。"""

    _START = 0
    _IN_THINK = 1
    _OUTSIDE = 2

    def __init__(self) -> None:
        self._state = self._START
        self._buf = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        """喂入增量文本分片，返回 `[(kind, chunk), ...]`，kind 为 `thinking` 或 `content`。"""
        if not text:
            return []
        self._buf += text
        out: list[tuple[str, str]] = []

        while self._buf:
            if self._state == self._START:
                stripped = self._buf.lstrip()
                if not stripped:
                    break
                if stripped.startswith(_THINK_OPEN):
                    idx = self._buf.index(_THINK_OPEN)
                    self._buf = self._buf[idx + len(_THINK_OPEN) :]
                    self._state = self._IN_THINK
                    continue
                if _THINK_OPEN.startswith(stripped):
                    # 可能是被截断的开头 `<thi`
                    break
                # 转入 _OUTSIDE 状态继续扫描，确保正文后与多块 <think> 同样被识别
                self._state = self._OUTSIDE
                continue
            elif self._state == self._IN_THINK:
                close_idx = self._buf.find(_THINK_CLOSE)
                if close_idx != -1:
                    if close_idx > 0:
                        out.append(("thinking", self._buf[:close_idx]))
                    self._buf = self._buf[close_idx + len(_THINK_CLOSE) :]
                    self._state = self._OUTSIDE
                    continue
                # 保留末尾可能构成部分 `</think>` 的前缀
                hold = _partial_suffix_len(self._buf, _THINK_CLOSE)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    out.append(("thinking", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break
            else:
                open_idx = self._buf.find(_THINK_OPEN)
                if open_idx != -1:
                    if open_idx > 0:
                        out.append(("content", self._buf[:open_idx]))
                    self._buf = self._buf[open_idx + len(_THINK_OPEN) :]
                    self._state = self._IN_THINK
                    continue
                # 保留末尾可能构成部分 `<think>` 的前缀
                hold = _partial_suffix_len(self._buf, _THINK_OPEN)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    out.append(("content", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break
        return out

    def flush(self) -> list[tuple[str, str]]:
        """流结束时冲刷缓冲内残余字符。"""
        if not self._buf:
            return []
        kind = "thinking" if self._state == self._IN_THINK else "content"
        rem = self._buf
        self._buf = ""
        return [(kind, rem)]


def _partial_suffix_len(text: str, marker: str) -> int:
    max_len = min(len(text), len(marker) - 1)
    for size in range(max_len, 0, -1):
        if text.endswith(marker[:size]):
            return size
    return 0


def split_think_content(text: str) -> tuple[str, str]:
    """从非流式完整文本中拆分 `(thinking, content)`。"""
    if not text:
        return "", ""
    parser = ThinkTagStreamParser()
    events = parser.feed(text) + parser.flush()
    thinking = "".join(chunk for k, chunk in events if k == "thinking")
    content = "".join(chunk for k, chunk in events if k == "content")
    return thinking.strip(), content.lstrip()


class ToolCallAccumulator:
    """按流式增量 index 拼接 OpenAI 风格 tool_calls 参数片段。"""

    def __init__(self) -> None:
        self._slots: dict[int, dict[str, str]] = {}
        self._id_to_slot: dict[str, int] = {}
        self._last_slot: int | None = None

    def feed_delta(self, raw_tool_calls: list[dict[str, Any]]) -> None:
        """吸收单个 chunk 的 `delta.tool_calls` 列表。

        兼容说明：
        - 当网关复用相同 `index` 却携带不同非空 `id` 时，自动分配新槽位防止串线覆写；
        - 函数名同时兼容真分片拼接（如 `get_` + `time`）、重复完整名去重（如 `search` + `search`）
          与累积式全名覆写（如 `get_` + `get_weather`）；权衡取舍在于同一工具名若由单字符连续重复组成，
          会被当作网关重发去重处理。
        """
        for tc in raw_tool_calls:
            raw_idx = tc.get("index")
            parsed_idx: int | None = None
            if raw_idx is not None and not isinstance(raw_idx, bool):
                try:
                    parsed_idx = int(raw_idx)
                except (TypeError, ValueError):
                    parsed_idx = None

            tc_id = str(tc["id"]) if tc.get("id") else ""
            if parsed_idx is not None:
                existing_slot = self._slots.get(parsed_idx)
                if existing_slot is not None and tc_id and existing_slot["id"] and existing_slot["id"] != tc_id:
                    idx = self._id_to_slot[tc_id] if tc_id in self._id_to_slot else max(self._slots.keys()) + 1
                else:
                    idx = parsed_idx
            elif tc_id and tc_id in self._id_to_slot:
                idx = self._id_to_slot[tc_id]
            elif tc_id:
                idx = max(self._slots.keys(), default=-1) + 1
            elif self._last_slot is not None:
                idx = self._last_slot
            else:
                idx = 0

            slot = self._slots.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            self._last_slot = idx
            if tc_id:
                slot["id"] = tc_id
                self._id_to_slot[tc_id] = idx
            fn = tc.get("function")
            if isinstance(fn, dict):
                if fn.get("name"):
                    fn_name = str(fn["name"])
                    if not slot["name"]:
                        slot["name"] = fn_name
                    elif fn_name == slot["name"]:
                        pass
                    elif fn_name.startswith(slot["name"]) and len(fn_name) > len(slot["name"]):
                        slot["name"] = fn_name
                    else:
                        slot["name"] += fn_name
                if fn.get("arguments"):
                    slot["arguments"] += str(fn["arguments"])

    def build(self) -> tuple[ToolCall, ...]:
        """构造有序聚合后的不可变 ToolCall 元组。"""
        out: list[ToolCall] = []
        for idx in sorted(self._slots.keys()):
            slot = self._slots[idx]
            raw_args = slot["arguments"]
            parsed_args: dict[str, Any] = {}
            if raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                    else:
                        parsed_args = {"_raw": raw_args}
                except json.JSONDecodeError:
                    parsed_args = {"_raw": raw_args}
            out.append(
                ToolCall(
                    id=slot["id"] or f"call_{idx}",
                    name=slot["name"],
                    arguments=parsed_args,
                    raw_arguments=raw_args,
                )
            )
        return tuple(out)


async def iter_sse_events(
    response: httpx.Response,
    *,
    strict_json: bool = False,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """按标准 SSE 协议逐帧异步解析 HTTP 响应流为 `(event_name, json_dict)`。"""
    event_name = ""
    data_lines: list[str] = []

    def _flush() -> tuple[str, dict[str, Any]] | None:
        nonlocal event_name, data_lines
        if not event_name and not data_lines:
            return None
        ev = event_name or "message"
        raw = "\n".join(data_lines).strip()
        event_name = ""
        data_lines = []
        if not raw or raw == "[DONE]":
            return (ev, {"_done": True}) if raw == "[DONE]" else None
        try:
            loaded = json.loads(raw)
            payload = loaded if isinstance(loaded, dict) else {"value": loaded}
        except json.JSONDecodeError as exc:
            logger.warning("[agent-llm.sse] SSE 帧 JSON 解析失败（strict=%s）: %.200s", strict_json, raw)
            if strict_json:
                raise LlmError(
                    "LLM_STREAM_INVALID_JSON",
                    f"SSE 帧 JSON 解析失败: {exc}",
                    status_code=502,
                    retryable=True,
                ) from exc
            payload = {"raw": raw}
        return (ev, payload)

    async for line in response.aiter_lines():
        if line == "":
            item = _flush()
            if item is not None:
                yield item
        elif line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            # 遵循 WHATWG SSE §9.2.6：仅剥离冒号后紧跟的单个前导空格
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            data_lines.append(val)

    tail = _flush()
    if tail is not None:
        yield tail
