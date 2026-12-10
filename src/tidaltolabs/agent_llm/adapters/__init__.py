"""Wire API 适配器集合与可扩展协议注册表。"""

from __future__ import annotations

from tidaltolabs.agent_llm.adapters.anthropic_messages import AnthropicMessagesAdapter
from tidaltolabs.agent_llm.adapters.base import (
    ChatWireAdapter,
    DecisionWireAdapter,
    EmbeddingWireAdapter,
    RerankWireAdapter,
)
from tidaltolabs.agent_llm.adapters.chat_decision import ChatStructuredDecisionAdapter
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
]
