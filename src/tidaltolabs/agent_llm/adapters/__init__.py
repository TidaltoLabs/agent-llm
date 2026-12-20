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
from tidaltolabs.agent_llm.adapters.systemone import (
    SystemOneAdapter,
    register_systemone_adapter,
)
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

    def clone(self) -> WireApiRegistry:
        """浅克隆协议注册表字典，避免在派生路由器时原地污染调用方共享实例。"""
        cloned = WireApiRegistry.__new__(WireApiRegistry)
        cloned._chat = dict(self._chat)
        cloned._decision = dict(self._decision)
        cloned._embedding = dict(self._embedding)
        cloned._rerank = dict(self._rerank)
        return cloned

    def _compute_registry_updates(
        self,
        adapter: ChatWireAdapter,
        *,
        eff_cap: Any | None,
        eff_pre: Any | None,
        eff_tr: Any | None,
    ) -> tuple[Any, dict[str, Any]] | None:
        from tidaltolabs.agent_llm.assembly import DEFAULT_TRANSFORM_REGISTRY
        from tidaltolabs.agent_llm.capabilities import DEFAULT_CAPABILITY_REGISTRY
        from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY

        bundle = getattr(adapter, "_registries", None)
        if bundle is None:
            return None
        updates: dict[str, Any] = {}
        if (
            eff_cap is not None
            and eff_cap is not DEFAULT_CAPABILITY_REGISTRY
            and bundle.capability_registry is DEFAULT_CAPABILITY_REGISTRY
        ):
            updates["capability_registry"] = eff_cap
        if (
            eff_pre is not None
            and eff_pre is not DEFAULT_PRESET_REGISTRY
            and bundle.preset_registry is DEFAULT_PRESET_REGISTRY
        ):
            updates["preset_registry"] = eff_pre
        if (
            eff_tr is not None
            and eff_tr is not DEFAULT_TRANSFORM_REGISTRY
            and bundle.transform_registry is DEFAULT_TRANSFORM_REGISTRY
        ):
            updates["transform_registry"] = eff_tr
        return (bundle, updates) if updates else None

    def with_synced_registries(
        self,
        *,
        registries: Any | None = None,
        capability_registry: Any | None = None,
        preset_registry: Any | None = None,
        transform_registry: Any | None = None,
        handoff_policy: Any | None = None,
    ) -> WireApiRegistry:
        """克隆注册表及受影响的内置对话适配器并绑定自定义注册表与 `handoff_policy`，绝不原地污染共享实例。"""
        import copy
        from dataclasses import replace

        eff_cap = capability_registry if capability_registry is not None else getattr(
            registries, "capability_registry", None
        )
        eff_pre = preset_registry if preset_registry is not None else getattr(
            registries, "preset_registry", None
        )
        eff_tr = transform_registry if transform_registry is not None else getattr(
            registries, "transform_registry", None
        )
        cloned = self.clone()
        for api, adapter in list(cloned._chat.items()):
            computed = self._compute_registry_updates(
                adapter, eff_cap=eff_cap, eff_pre=eff_pre, eff_tr=eff_tr
            )
            need_handoff = (
                handoff_policy is not None
                and hasattr(adapter, "_handoff_policy")
                and getattr(adapter, "_handoff_policy", None) is None
            )
            if computed is not None or need_handoff:
                adapter_copy = copy.copy(adapter)
                if computed is not None:
                    bundle, updates = computed
                    adapter_copy._registries = replace(bundle, **updates)  # type: ignore[attr-defined]
                if need_handoff:
                    adapter_copy._handoff_policy = handoff_policy  # type: ignore[attr-defined]
                cloned._chat[api] = adapter_copy
        return cloned

    def sync_default_registries(
        self,
        *,
        registries: Any | None = None,
        capability_registry: Any | None = None,
        preset_registry: Any | None = None,
        transform_registry: Any | None = None,
        handoff_policy: Any | None = None,
    ) -> None:
        """当外部注入自定义能力/预设/变换注册表或 `handoff_policy` 时，原地同步仍使用全局默认的内置适配器。"""
        from dataclasses import replace

        eff_cap = capability_registry if capability_registry is not None else getattr(
            registries, "capability_registry", None
        )
        eff_pre = preset_registry if preset_registry is not None else getattr(
            registries, "preset_registry", None
        )
        eff_tr = transform_registry if transform_registry is not None else getattr(
            registries, "transform_registry", None
        )
        for adapter in self._chat.values():
            computed = self._compute_registry_updates(
                adapter, eff_cap=eff_cap, eff_pre=eff_pre, eff_tr=eff_tr
            )
            if computed is not None:
                bundle, updates = computed
                adapter._registries = replace(bundle, **updates)  # type: ignore[attr-defined]
            if (
                handoff_policy is not None
                and hasattr(adapter, "_handoff_policy")
                and getattr(adapter, "_handoff_policy", None) is None
            ):
                adapter._handoff_policy = handoff_policy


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
    "register_systemone_adapter",
]
