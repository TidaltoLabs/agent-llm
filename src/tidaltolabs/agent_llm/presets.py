"""主流国际与国内模型网关预设注册表（零重依赖、支持按 base_url 自动识别与通用兜底）。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from tidaltolabs.agent_llm.errors import ProviderConfigError
from tidaltolabs.agent_llm.types import AuthConfig, AuthType, ProviderConfig


@dataclass(frozen=True)
class ProviderPreset:
    """不可变的供应商网关接入预设。"""

    id: str
    display_name: str
    default_api: str = "openai-completions"
    default_base_url: str = ""
    default_auth_type: AuthType = "bearer"
    default_auth_header: str = "Authorization"
    default_query_param: str = "key"
    default_headers: Mapping[str, str] = field(default_factory=dict)
    url_patterns: tuple[str, ...] = ()
    default_compat: Mapping[str, Any] = field(default_factory=dict)
    models_endpoint_path: str | None = None
    api_version_default: str | None = None

    def matches_url(self, base_url: str) -> bool:
        """判断给定 base_url 是否命中当前预设特征。"""
        lowered = (base_url or "").strip().lower()
        if not lowered or not self.url_patterns:
            return False
        return any(re.search(pat, lowered) is not None for pat in self.url_patterns)

    def build_provider(
        self,
        *,
        api_key: str = "",
        id: str | None = None,
        base_url: str | None = None,
        timeout_ms: int = 60_000,
        default_headers: Mapping[str, str] | None = None,
        proxy_url: str | None = None,
        api_version: str | None = None,
    ) -> ProviderConfig:
        """基于当前预设快速构造强类型 ProviderConfig。"""
        eff_base = (base_url or self.default_base_url).rstrip("/")
        if not eff_base:
            raise ProviderConfigError(f"预设 {self.id} 未包含默认地址，请显式传入 base_url")
        headers = {str(k): str(v) for k, v in self.default_headers.items()}
        if default_headers:
            headers.update({str(k): str(v) for k, v in default_headers.items()})
        auth_type: AuthType = self.default_auth_type
        if not api_key and auth_type != "none":
            auth_type = "none" if self.id in {"ollama", "vllm", "sglang"} else auth_type
        auth = AuthConfig(
            type=auth_type,
            token=api_key,
            header_name=self.default_auth_header,
            query_param=self.default_query_param,
        )
        eff_api_ver = api_version if api_version is not None else self.api_version_default
        extra_options: dict[str, Any] = {}
        if eff_api_ver:
            extra_options["api_version"] = eff_api_ver
        return ProviderConfig(
            id=id or self.id,
            base_url=eff_base,
            auth=auth,
            timeout_ms=timeout_ms,
            default_headers=headers,
            proxy_url=proxy_url,
            preset=self.id,
            extra_options=extra_options,
        )


#: 内置国内外主流网关预设表（吸收 zcode / pi-ai / LiteLLM 公开标准端点特征）。
DEFAULT_PROVIDER_PRESETS: tuple[ProviderPreset, ...] = (
    # ---- 国际主流网关 ----
    ProviderPreset(
        id="openai",
        display_name="OpenAI Official",
        default_api="openai-completions",
        default_base_url="https://api.openai.com/v1",
        url_patterns=(r"://api\.openai\.com(?:/|$)",),
        default_compat={"supports_top_k": False},
    ),
    ProviderPreset(
        id="anthropic",
        display_name="Anthropic Official",
        default_api="anthropic-messages",
        default_base_url="https://api.anthropic.com",
        default_auth_type="header",
        default_auth_header="x-api-key",
        default_headers={"anthropic-version": "2023-06-01"},
        url_patterns=(r"://api\.anthropic\.com(?:/|$)",),
        models_endpoint_path="/v1/models",
        default_compat={
            "cache_strategy": "anthropic_cache_control",
            "mutually_exclusive_temp_top_p": True,
            "supports_temperature_with_thinking": False,
        },
    ),
    ProviderPreset(
        id="google",
        display_name="Google Gemini API",
        default_api="google-genai",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        default_auth_type="query",
        default_query_param="key",
        url_patterns=(r"://generativelanguage\.googleapis\.com(?:/|$)",),
        models_endpoint_path="/models",
    ),
    ProviderPreset(
        id="openrouter",
        display_name="OpenRouter",
        default_api="openai-completions",
        default_base_url="https://openrouter.ai/api/v1",
        default_headers={"X-Title": "TidaltoLabs Agent"},
        url_patterns=(r"://openrouter\.ai(?:/|$)",),
        default_compat={
            "thinking_control": "openrouter",
            "reasoning_extract": "both",
            "supports_usage_in_streaming": True,
        },
    ),
    ProviderPreset(
        id="azure",
        display_name="Azure OpenAI",
        default_api="openai-completions",
        default_base_url="",
        default_auth_type="header",
        default_auth_header="api-key",
        url_patterns=(
            r"\.openai\.azure\.com(?:/|$)",
            r"\.cognitiveservices\.azure\.com(?:/|$)",
        ),
        api_version_default="2024-10-21",
        default_compat={"supports_top_k": False},
    ),
    ProviderPreset(
        id="ollama",
        display_name="Ollama Local",
        default_api="openai-completions",
        default_base_url="http://127.0.0.1:11434/v1",
        default_auth_type="none",
        url_patterns=(r"://(?:localhost|127\.0\.0\.1|0\.0\.0\.0):11434(?:/|$)",),
        default_compat={
            "thinking_control": "ollama",
            "supports_usage_in_streaming": False,
        },
    ),
    ProviderPreset(
        id="vllm",
        display_name="vLLM OpenAI Server",
        default_api="openai-completions",
        default_base_url="http://127.0.0.1:8000/v1",
        default_auth_type="bearer",
        default_compat={
            "thinking_budget_field": "thinking_token_budget",
        },
    ),
    ProviderPreset(
        id="sglang",
        display_name="SGLang OpenAI Server",
        default_api="openai-completions",
        default_base_url="http://127.0.0.1:30000/v1",
        default_auth_type="bearer",
        default_compat={
            "thinking_budget_field": "thinking_budget",
        },
    ),
    # ---- 国内主流模型与云网关 ----
    ProviderPreset(
        id="deepseek",
        display_name="DeepSeek Official",
        default_api="openai-completions",
        default_base_url="https://api.deepseek.com/v1",
        url_patterns=(r"://api\.deepseek\.com(?:/|$)",),
        default_compat={
            "thinking_control": "deepseek_thinking",
            "reasoning_extract": "reasoning_content",
            "flatten_text_content_list": True,
            "requires_reasoning_content_in_tool_loop": True,
        },
    ),
    ProviderPreset(
        id="dashscope",
        display_name="Alibaba DashScope / Bailian",
        default_api="openai-completions",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        url_patterns=(
            r"://dashscope(?:-intl)?\.aliyuncs\.com(?:/|$)",
            r"://coding\.dashscope\.aliyuncs\.com(?:/|$)",
            r"\.maas\.aliyuncs\.com(?:/|$)",
        ),
        default_compat={
            "thinking_control": "dashscope",
            "thinking_budget_field": "thinking_budget",
            "reasoning_extract": "reasoning_content",
            "drop_cache_control": False,
        },
    ),
    ProviderPreset(
        id="zhipu",
        display_name="Zhipu BigModel / Z.ai",
        default_api="openai-completions",
        default_base_url="https://open.bigmodel.cn/api/paas/v4",
        url_patterns=(
            r"://open\.bigmodel\.cn(?:/|$)",
            r"://api\.z\.ai(?:/|$)",
        ),
        models_endpoint_path="/models",
        default_compat={
            "thinking_control": "zai",
            "max_tokens_field": "max_tokens",
            "flatten_text_content_list": True,
            "requires_reasoning_content_in_tool_loop": True,
            "min_temperature": 0.01,
            "zai_tool_stream": True,
        },
    ),
    ProviderPreset(
        id="moonshot",
        display_name="Moonshot AI / Kimi",
        default_api="openai-completions",
        default_base_url="https://api.moonshot.cn/v1",
        url_patterns=(
            r"://api\.moonshot\.(?:cn|ai)(?:/|$)",
            r"://api\.kimi\.(?:com|ai)(?:/|$)",
        ),
        default_compat={
            "thinking_control": "zai",
            "reasoning_extract": "reasoning_content",
            "requires_reasoning_content_in_tool_loop": True,
            "min_temperature": 0.0,
        },
    ),
    ProviderPreset(
        id="minimax",
        display_name="MiniMax",
        default_api="openai-completions",
        default_base_url="https://api.minimaxi.com/v1",
        url_patterns=(
            r"://api\.minimax(?:i)?\.(?:chat|com|cn)(?:/|$)",
        ),
        default_compat={
            "thinking_control": "minimax",
            "reasoning_extract": "reasoning_content",
            "min_temperature": 0.01,
            "drop_cache_control": False,
        },
    ),
    ProviderPreset(
        id="volcengine",
        display_name="Volcengine Ark / Doubao",
        default_api="openai-completions",
        default_base_url="https://ark.cn-beijing.volces.com/api/v3",
        url_patterns=(r"://ark\.[^/]*volces\.com(?:/|$)",),
        models_endpoint_path="/models",
        default_compat={
            "thinking_control": "volcengine",
            "reasoning_extract": "reasoning_content",
        },
    ),
    ProviderPreset(
        id="siliconflow",
        display_name="SiliconFlow",
        default_api="openai-completions",
        default_base_url="https://api.siliconflow.cn/v1",
        url_patterns=(r"://api\.siliconflow\.(?:cn|com)(?:/|$)",),
        default_compat={
            "reasoning_extract": "reasoning_content",
        },
    ),
    ProviderPreset(
        id="generic",
        display_name="Generic Wire Protocol Fallback",
        default_api="openai-completions",
    ),
)


class ProviderPresetRegistry:
    """可扩展的网关预设注册表：显式 preset > base_url 特征 > generic 纯协议兜底。"""

    def __init__(self, presets: tuple[ProviderPreset, ...] = DEFAULT_PROVIDER_PRESETS) -> None:
        self._presets: dict[str, ProviderPreset] = {p.id: p for p in presets}

    def register(self, preset: ProviderPreset) -> None:
        """注册或覆盖网关预设。"""
        self._presets[preset.id] = preset

    def get(self, preset_id: str) -> ProviderPreset | None:
        """按预设 ID 查询；不存在返回 None。"""
        return self._presets.get(preset_id.strip().lower())

    def list_presets(self) -> tuple[ProviderPreset, ...]:
        """列出当前全部已注册预设。"""
        return tuple(self._presets.values())

    def detect(self, provider: ProviderConfig) -> ProviderPreset:
        """按显式 preset > base_url 正则 > generic 兜底解析供应商预设。"""
        if provider.preset:
            explicit = self.get(provider.preset)
            if explicit is not None:
                return explicit
            return self._presets["generic"]

        for preset in self._presets.values():
            if preset.id == "generic":
                continue
            if preset.matches_url(provider.base_url):
                return preset

        return self._presets["generic"]


#: 全局默认网关预设注册表
DEFAULT_PRESET_REGISTRY = ProviderPresetRegistry()
