"""可扩展思考参数编码器协议与线程安全注册表。

统一收敛 OpenAI 兼容网关、Anthropic Messages 与 Google Gemini 的思考开关及预算参数构造逻辑，
消除 `capabilities.py` 与各协议适配器之间的重复 `if/elif` 分支，同时严格保持既有 1.x 协议行为不变。
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from tidaltolabs.agent_llm.errors import LlmError
from tidaltolabs.agent_llm.types import ChatOptions, UnsupportedParamPolicy


def _unwrap_effort(val: Any) -> str | None:
    """归一化非空字符串形态的 reasoning_effort。"""
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _emit_diagnostic(
    policy: UnsupportedParamPolicy,
    diagnostics: list[str] | None,
    code: str,
    detail: str,
) -> None:
    """按分级策略记录诊断信息或在 raise 策略下抛错（避免循环依赖 assembly.py）。"""
    if policy == "raise":
        raise LlmError("UNSUPPORTED_PARAM", detail, status_code=400, retryable=False)
    if diagnostics is not None:
        diagnostics.append(code)


@dataclass(frozen=True, kw_only=True)
class ThinkingEncodeResult:
    """思考参数编码结果。"""

    fields: dict[str, Any] = field(default_factory=dict)
    reasoning_active: bool = False
    thinking_managed: bool = False
    max_tokens_override: int | None = None
    target_key: str | None = None


@runtime_checkable
class ThinkingEncoder(Protocol):
    """思考开关与推理预算编码器窄协议。"""

    def encode_extra_body(self, enabled: bool) -> dict[str, Any]:
        """将布尔思考开关翻译为 OpenAI 兼容网关的私有请求体字段；不适用时返回空字典。"""
        ...

    def encode(
        self,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: UnsupportedParamPolicy = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        """将统一 `ChatOptions` 编码为请求体思考字段及控制标记。"""
        ...


class _NoopThinkingEncoder:
    """无思考开关协议占位编码器（对应 `none`）。"""

    def encode_extra_body(self, enabled: bool) -> dict[str, Any]:
        del enabled
        return {}

    def encode(
        self,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: UnsupportedParamPolicy = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        del options, compat, max_tokens, max_output_tokens_cap, policy, diagnostics
        return ThinkingEncodeResult()


class _ThinkingTypeEncoder:
    """`thinking: {"type": "enabled" | "disabled"}` 系列编码器（DeepSeek / ZAI / 火山引擎）。"""

    def __init__(
        self,
        *,
        allow_clear_thinking: bool = False,
        allow_effort: bool = False,
        trigger_on_clear_thinking: bool = False,
    ) -> None:
        self._allow_clear_thinking = allow_clear_thinking
        self._allow_effort = allow_effort
        self._trigger_on_clear_thinking = trigger_on_clear_thinking

    def encode_extra_body(self, enabled: bool) -> dict[str, Any]:
        return {"thinking": {"type": "enabled" if enabled else "disabled"}}

    def encode(
        self,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: UnsupportedParamPolicy = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        del compat, max_tokens, max_output_tokens_cap, policy, diagnostics
        if self._trigger_on_clear_thinking:
            should_encode = options.enable_thinking is not None or options.clear_thinking is not None
        else:
            should_encode = options.enable_thinking is not None
        if not should_encode:
            return ThinkingEncodeResult()

        is_enabled = (
            (options.enable_thinking is None or bool(options.enable_thinking))
            if self._trigger_on_clear_thinking
            else bool(options.enable_thinking)
        )
        t_obj: dict[str, Any] = {"type": "enabled" if is_enabled else "disabled"}
        if self._allow_clear_thinking and options.clear_thinking is not None:
            t_obj["clear_thinking"] = bool(options.clear_thinking)
        fields: dict[str, Any] = {"thinking": t_obj}
        if is_enabled and self._allow_effort:
            eff_str = _unwrap_effort(options.reasoning_effort)
            if eff_str:
                fields["reasoning_effort"] = eff_str
        return ThinkingEncodeResult(fields=fields, reasoning_active=is_enabled, thinking_managed=True)


class _QwenChatTemplateEncoder:
    """Qwen `chat_template_kwargs.enable_thinking` 编码器。"""

    def encode_extra_body(self, enabled: bool) -> dict[str, Any]:
        return {"chat_template_kwargs": {"enable_thinking": bool(enabled)}}

    def encode(
        self,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: UnsupportedParamPolicy = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        del compat, max_tokens, max_output_tokens_cap, policy, diagnostics
        if options.enable_thinking is None:
            return ThinkingEncodeResult()
        eff_thinking = bool(options.enable_thinking)
        template_kwargs: dict[str, Any] = {"enable_thinking": eff_thinking}
        fields: dict[str, Any] = {}
        if eff_thinking:
            if options.preserve_thinking is not None:
                template_kwargs["preserve_thinking"] = options.preserve_thinking
            eff_str = _unwrap_effort(options.reasoning_effort)
            if eff_str:
                fields["reasoning_effort"] = eff_str
        fields["chat_template_kwargs"] = template_kwargs
        return ThinkingEncodeResult(fields=fields, reasoning_active=eff_thinking, thinking_managed=True)


class _DashScopeEncoder:
    """阿里云百炼 DashScope 顶层 `enable_thinking` / `thinking_budget` 编码器。"""

    def encode_extra_body(self, enabled: bool) -> dict[str, Any]:
        return {"enable_thinking": bool(enabled)}

    def encode(
        self,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: UnsupportedParamPolicy = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        del compat, max_tokens, max_output_tokens_cap, policy, diagnostics
        if options.enable_thinking is None and options.thinking_budget_tokens is None:
            return ThinkingEncodeResult()
        eff_thinking = True if options.enable_thinking is None else bool(options.enable_thinking)
        fields: dict[str, Any] = {"enable_thinking": eff_thinking}
        if eff_thinking and options.thinking_budget_tokens is not None:
            fields["thinking_budget"] = int(options.thinking_budget_tokens)
        return ThinkingEncodeResult(fields=fields, reasoning_active=eff_thinking, thinking_managed=True)


class _BooleanFieldEncoder:
    """单布尔字段思考开关编码器（MiniMax `reasoning_split` / Ollama `think`）。"""

    def __init__(self, field_name: str) -> None:
        self._field_name = field_name

    def encode_extra_body(self, enabled: bool) -> dict[str, Any]:
        return {self._field_name: bool(enabled)}

    def encode(
        self,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: UnsupportedParamPolicy = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        del compat, max_tokens, max_output_tokens_cap, policy, diagnostics
        if options.enable_thinking is None:
            return ThinkingEncodeResult()
        eff_thinking = bool(options.enable_thinking)
        return ThinkingEncodeResult(
            fields={self._field_name: eff_thinking},
            reasoning_active=eff_thinking,
            thinking_managed=True,
        )


class _OpenRouterEncoder:
    """OpenRouter `reasoning: {"effort": ...} | {"enabled": ...}` 编码器。"""

    def encode_extra_body(self, enabled: bool) -> dict[str, Any]:
        return {"reasoning": {"enabled": bool(enabled)}}

    def encode(
        self,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: UnsupportedParamPolicy = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        del compat, max_tokens, max_output_tokens_cap, policy, diagnostics
        eff_str = _unwrap_effort(options.reasoning_effort)
        if eff_str:
            return ThinkingEncodeResult(
                fields={"reasoning": {"effort": eff_str}},
                reasoning_active=eff_str.lower() != "none",
                thinking_managed=True,
            )
        if options.enable_thinking is not None:
            eff_thinking = bool(options.enable_thinking)
            return ThinkingEncodeResult(
                fields={"reasoning": {"enabled": eff_thinking}},
                reasoning_active=eff_thinking,
                thinking_managed=True,
            )
        return ThinkingEncodeResult()


class _OpenAiEffortEncoder:
    """OpenAI `reasoning_effort` 编码器（不输出私有 OpenAI 兼容思考开关字段）。"""

    def encode_extra_body(self, enabled: bool) -> dict[str, Any]:
        del enabled
        return {}

    def encode(
        self,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: UnsupportedParamPolicy = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        del compat, max_tokens, max_output_tokens_cap, policy, diagnostics
        if not options.reasoning_effort:
            return ThinkingEncodeResult()
        eff_str = _unwrap_effort(options.reasoning_effort)
        if not eff_str:
            return ThinkingEncodeResult()
        return ThinkingEncodeResult(
            fields={"reasoning_effort": eff_str},
            reasoning_active=eff_str.lower() != "none",
            thinking_managed=True,
        )


class _AnthropicBudgetEncoder:
    """Anthropic 扩展思考 `thinking: {"type": "enabled", "budget_tokens": ...}` 编码器。"""

    def encode_extra_body(self, enabled: bool) -> dict[str, Any]:
        del enabled
        return {}

    def encode(
        self,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: UnsupportedParamPolicy = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        del compat
        thinking_on = options.enable_thinking is True or (
            options.enable_thinking is None and options.thinking_budget_tokens is not None
        )
        if not thinking_on:
            return ThinkingEncodeResult(
                reasoning_active=False,
                thinking_managed=options.enable_thinking is not None,
            )

        raw_budget = 4096 if options.thinking_budget_tokens is None else int(options.thinking_budget_tokens)
        budget = raw_budget
        if max_output_tokens_cap is not None and 0 < max_output_tokens_cap <= 1024:
            _emit_diagnostic(
                policy,
                diagnostics,
                f"anthropic_thinking_budget_unsatisfiable:{max_output_tokens_cap}",
                (
                    f"Anthropic 输出上限 {max_output_tokens_cap} <= 1024，"
                    "无法满足最小扩展思考预算要求，已跳过启用 thinking"
                ),
            )
            return ThinkingEncodeResult(reasoning_active=False, thinking_managed=True)

        if budget < 1024:
            budget = 1024
            _emit_diagnostic(
                policy,
                diagnostics,
                f"clamped_min_anthropic_thinking_budget:{raw_budget}->1024",
                f"Anthropic 扩展思考预算最小为 1024，已将 thinking_budget_tokens={raw_budget} 钳制为 1024",
            )

        max_tokens_override: int | None = None
        if max_tokens is not None and max_tokens <= budget:
            desired_max = budget + 1024
            if max_output_tokens_cap is not None and max_output_tokens_cap > 0 and desired_max > max_output_tokens_cap:
                max_tokens_override = max_output_tokens_cap
                _emit_diagnostic(
                    policy,
                    diagnostics,
                    f"clamped_anthropic_max_tokens:{desired_max}->{max_output_tokens_cap}",
                    f"Anthropic max_tokens={desired_max} 超出模型输出上限 {max_output_tokens_cap}，已钳制",
                )
                if budget >= max_output_tokens_cap:
                    orig_budget = budget
                    budget = max(1024, max_output_tokens_cap - 1024)
                    _emit_diagnostic(
                        policy,
                        diagnostics,
                        f"clamped_anthropic_thinking_budget:{orig_budget}->{budget}",
                        f"Anthropic thinking_budget_tokens={orig_budget} 超出可用输出上限，已钳制为 {budget}",
                    )
            else:
                max_tokens_override = desired_max
                if diagnostics is not None:
                    diagnostics.append(f"raised_anthropic_max_tokens:{max_tokens}->{desired_max}")

        return ThinkingEncodeResult(
            fields={"thinking": {"type": "enabled", "budget_tokens": budget}},
            reasoning_active=True,
            thinking_managed=True,
            max_tokens_override=max_tokens_override,
        )


class _GeminiBudgetEncoder:
    """Google Gemini `generationConfig.thinkingConfig` 编码器。"""

    def encode_extra_body(self, enabled: bool) -> dict[str, Any]:
        del enabled
        return {}

    def encode(
        self,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: UnsupportedParamPolicy = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        del max_tokens, max_output_tokens_cap, policy, diagnostics
        uses_level = bool(compat.get("uses_thinking_level")) if compat else False
        thinking_managed = bool(
            options.enable_thinking is not None
            or options.thinking_budget_tokens is not None
            or (uses_level and options.reasoning_effort)
        )
        if not thinking_managed:
            return ThinkingEncodeResult()

        thinking_cfg: dict[str, Any] = {}
        if options.enable_thinking is False:
            thinking_cfg["includeThoughts"] = False
            thinking_cfg["thinkingBudget"] = 0
            reasoning_active = False
        else:
            thinking_cfg["includeThoughts"] = True
            reasoning_active = True
            if uses_level and options.reasoning_effort:
                effort_str = _unwrap_effort(options.reasoning_effort)
                if effort_str:
                    thinking_cfg["thinkingLevel"] = effort_str.upper()
            elif options.thinking_budget_tokens is not None:
                thinking_cfg["thinkingBudget"] = int(options.thinking_budget_tokens)
        return ThinkingEncodeResult(
            fields={"thinkingConfig": thinking_cfg},
            reasoning_active=reasoning_active,
            thinking_managed=True,
            target_key="generationConfig",
        )


class ThinkingEncoderRegistry:
    """线程安全的思考参数编码器注册表，支持动态注册与覆写策略。"""

    def __init__(self, encoders: Mapping[str, ThinkingEncoder] | None = None) -> None:
        self._lock = threading.RLock()
        self._encoders: dict[str, ThinkingEncoder] = {}
        if encoders:
            for name, encoder in encoders.items():
                self.register(name, encoder)

    @staticmethod
    def _normalize_name(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"ThinkingEncoder 名称必须为非空字符串，实际：{name!r}")
        return name.strip().lower()

    def register(self, name: str, encoder: ThinkingEncoder) -> None:
        """线程安全地注册或覆盖指定名称的思考参数编码器。"""
        key = self._normalize_name(name)
        if not isinstance(encoder, ThinkingEncoder):
            raise TypeError(f"encoder 必须实现 ThinkingEncoder 协议，实际：{type(encoder).__name__}")
        with self._lock:
            self._encoders[key] = encoder

    def get(self, name: str) -> ThinkingEncoder | None:
        """按策略名查询编码器；不存在返回 `None`。"""
        if not isinstance(name, str) or not name.strip():
            return None
        with self._lock:
            return self._encoders.get(name.strip().lower())

    def list_names(self) -> tuple[str, ...]:
        """线程安全地返回当前全部已注册策略名称（按插入顺序）。"""
        with self._lock:
            return tuple(self._encoders.keys())

    def encode_extra_body(self, name: str, enabled: bool) -> dict[str, Any]:
        """使用指定策略将布尔思考开关编码为 OpenAI 兼容私有请求体字段。"""
        encoder = self.get(name)
        if encoder is None:
            return {}
        return dict(encoder.encode_extra_body(enabled))

    def encode(
        self,
        name: str,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: UnsupportedParamPolicy = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        """使用指定策略将 `ChatOptions` 编码为请求体字段与控制状态。"""
        encoder = self.get(name)
        if encoder is None:
            return ThinkingEncodeResult()
        return encoder.encode(
            options,
            compat=compat,
            max_tokens=max_tokens,
            max_output_tokens_cap=max_output_tokens_cap,
            policy=policy,
            diagnostics=diagnostics,
        )


def build_default_thinking_encoder_registry() -> ThinkingEncoderRegistry:
    """构建预注册全部内置 `thinking_control` 策略的注册表实例。"""
    return ThinkingEncoderRegistry(
        {
            "none": _NoopThinkingEncoder(),
            "deepseek_thinking": _ThinkingTypeEncoder(
                allow_clear_thinking=False,
                allow_effort=True,
                trigger_on_clear_thinking=True,
            ),
            "zai": _ThinkingTypeEncoder(
                allow_clear_thinking=True,
                allow_effort=True,
                trigger_on_clear_thinking=True,
            ),
            "volcengine": _ThinkingTypeEncoder(
                allow_clear_thinking=False,
                allow_effort=False,
                trigger_on_clear_thinking=False,
            ),
            "qwen_chat_template": _QwenChatTemplateEncoder(),
            "dashscope": _DashScopeEncoder(),
            "minimax": _BooleanFieldEncoder("reasoning_split"),
            "ollama": _BooleanFieldEncoder("think"),
            "openrouter": _OpenRouterEncoder(),
            "openai_effort": _OpenAiEffortEncoder(),
            "anthropic_budget": _AnthropicBudgetEncoder(),
            "gemini_budget": _GeminiBudgetEncoder(),
        }
    )


#: 全局默认思考参数编码器注册表
DEFAULT_THINKING_ENCODER_REGISTRY = build_default_thinking_encoder_registry()


def get_default_thinking_encoder_registry() -> ThinkingEncoderRegistry:
    """获取全局默认 `ThinkingEncoderRegistry` 实例。"""
    return DEFAULT_THINKING_ENCODER_REGISTRY


def register_thinking_encoder(name: str, encoder: ThinkingEncoder) -> None:
    """向全局默认 `ThinkingEncoderRegistry` 注册或覆盖思考参数编码器。"""
    DEFAULT_THINKING_ENCODER_REGISTRY.register(name, encoder)


__all__ = [
    "DEFAULT_THINKING_ENCODER_REGISTRY",
    "ThinkingEncodeResult",
    "ThinkingEncoder",
    "ThinkingEncoderRegistry",
    "build_default_thinking_encoder_registry",
    "get_default_thinking_encoder_registry",
    "register_thinking_encoder",
]
