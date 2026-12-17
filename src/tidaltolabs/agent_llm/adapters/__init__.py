"""Wire API 适配器集合与可扩展协议注册表。"""

from __future__ import annotations

from typing import Any

from tidaltolabs.agent_llm.adapters.anthropic_messages import AnthropicMessagesAdapter
from tidaltolabs.agent_llm.adapters.base import (
    ChatWireAdapter,
    DecisionWireAdapter,
    EmbeddingWireAdapter,
    RerankWireAdapter,
)
from tidaltolabs.agent_llm.adapters.chat_decision import (
    ChatStructuredDecisionAdapter,
    decide_via_chat_client,
)
from tidaltolabs.agent_llm.adapters.cohere_rerank import CohereRerankAdapter
from tidaltolabs.agent_llm.adapters.google_genai import GoogleGenAiAdapter
from tidaltolabs.agent_llm.adapters.noop import NoopDecisionAdapter, NoopRerankAdapter
from tidaltolabs.agent_llm.adapters.openai_completions import OpenAiCompletionsAdapter
from tidaltolabs.agent_llm.adapters.openai_embeddings import OpenAiEmbeddingsAdapter
from tidaltolabs.agent_llm.adapters.openai_responses import OpenAiResponsesAdapter
from tidaltolabs.agent_llm.adapters.systemone import SystemOneAdapter
from tidaltolabs.agent_llm.errors import UnsupportedWireApiError


class WireApiRegistry:
    """四类模型的 Wire API 协议注册表，支持动态注册扩展协议。"""

    def __init__(self) -> None:
        self._chat: dict[str, ChatWireAdapter] = {
            "openai-completions": OpenAiCompletionsAdapter(),
            "openai-responses": OpenAiResponsesAdapter(),
            "anthropic-messages": AnthropicMessagesAdapter(),
            "google-genai": GoogleGenAiAdapter(),
        }
        self._decision: dict[str, DecisionWireAdapter] = {
            "systemone": SystemOneAdapter(),
            "chat-structured-decision": ChatStructuredDecisionAdapter(),
            "noop": NoopDecisionAdapter(),
        }
        self._embedding: dict[str, EmbeddingWireAdapter] = {
            "openai-embeddings": OpenAiEmbeddingsAdapter(),
        }
        self._rerank: dict[str, RerankWireAdapter] = {
            "cohere-rerank": CohereRerankAdapter(),
            "noop": NoopRerankAdapter(),
        }

    def register_chat(self, api: str, adapter: ChatWireAdapter) -> None:
        self._chat[api] = adapter

    def register_decision(self, api: str, adapter: DecisionWireAdapter) -> None:
        self._decision[api] = adapter

    def register_embedding(self, api: str, adapter: EmbeddingWireAdapter) -> None:
        self._embedding[api] = adapter

    def register_rerank(self, api: str, adapter: RerankWireAdapter) -> None:
        self._rerank[api] = adapter

    def get_chat(self, api: str) -> ChatWireAdapter:
        if api not in self._chat:
            raise UnsupportedWireApiError("chat", api)
        return self._chat[api]

    def get_decision(self, api: str) -> DecisionWireAdapter:
        if api not in self._decision:
            raise UnsupportedWireApiError("decision", api)
        return self._decision[api]

    def get_embedding(self, api: str) -> EmbeddingWireAdapter:
        if api not in self._embedding:
            raise UnsupportedWireApiError("embedding", api)
        return self._embedding[api]

    def get_rerank(self, api: str) -> RerankWireAdapter:
        if api not in self._rerank:
            raise UnsupportedWireApiError("rerank", api)
        return self._rerank[api]

    def sync_default_registries(
        self,
        *,
        capability_registry: Any | None = None,
        preset_registry: Any | None = None,
        transform_registry: Any | None = None,
    ) -> None:
        """当外部注入自定义能力/预设/变换注册表时，同步绑定仍引用全局默认表的内置对话适配器。"""
        from tidaltolabs.agent_llm.assembly import DEFAULT_TRANSFORM_REGISTRY
        from tidaltolabs.agent_llm.capabilities import DEFAULT_CAPABILITY_REGISTRY
        from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY

        for adapter in self._chat.values():
            if (
                capability_registry is not None
                and getattr(adapter, "_capability_registry", None) is DEFAULT_CAPABILITY_REGISTRY
            ):
                adapter._capability_registry = capability_registry  # type: ignore[attr-defined]
            if preset_registry is not None and getattr(adapter, "_preset_registry", None) is DEFAULT_PRESET_REGISTRY:
                adapter._preset_registry = preset_registry  # type: ignore[attr-defined]
            if (
                transform_registry is not None
                and getattr(adapter, "_transform_registry", None) is DEFAULT_TRANSFORM_REGISTRY
            ):
                adapter._transform_registry = transform_registry  # type: ignore[attr-defined]


__all__ = [
    "AnthropicMessagesAdapter",
    "ChatStructuredDecisionAdapter",
    "ChatWireAdapter",
    "CohereRerankAdapter",
    "DecisionWireAdapter",
    "EmbeddingWireAdapter",
    "GoogleGenAiAdapter",
    "NoopDecisionAdapter",
    "NoopRerankAdapter",
    "OpenAiCompletionsAdapter",
    "OpenAiEmbeddingsAdapter",
    "OpenAiResponsesAdapter",
    "RerankWireAdapter",
    "SystemOneAdapter",
    "WireApiRegistry",
    "decide_via_chat_client",
]
