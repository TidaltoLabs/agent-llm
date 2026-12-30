"""agent-llm v1.5.0 可扩展性与轻耦合收口单元测试。"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest

from tidaltolabs.agent_llm import (
    DEFAULT_CAPABILITY_REGISTRY,
    DEFAULT_PRESET_REGISTRY,
    AnthropicMessagesAdapter,
    AsyncHttpClientLike,
    AuthConfig,
    BudgetDimension,
    BudgetExceededError,
    BudgetLedgerRecordResult,
    BudgetLedgerState,
    BudgetLedgerStore,
    ChatOptions,
    EvolveBudgetGuard,
    GoogleGenAiAdapter,
    InMemoryBudgetLedgerStore,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelSpec,
    PingResult,
    ProviderConfig,
    ProviderPreset,
    ProviderPresetRegistry,
    RouterOptions,
    SlotBinding,
    ThinkingEncoder,
    ThinkingEncodeResult,
    ThinkingEncoderRegistry,
    TokenUsage,
    WireApiRegistry,
    assemble_chat_request,
    build_default_thinking_encoder_registry,
    get_default_thinking_encoder_registry,
    load_config_file,
    parse_config_dict,
    register_thinking_encoder,
    thinking_extra_body,
)
from tidaltolabs.agent_llm.adapters.noop import NoopDecisionAdapter, NoopRerankAdapter
from tidaltolabs.agent_llm.pool import HttpClientPool


class _CustomThinkingEncoder:
    """自定义思考编码器测试实现。"""

    def __init__(self, key: str) -> None:
        self.key = key

    def encode_extra_body(self, enabled: bool) -> dict[str, Any]:
        return {self.key: {"on": bool(enabled)}}

    def encode(
        self,
        options: ChatOptions,
        *,
        compat: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens_cap: int | None = None,
        policy: str = "warn",
        diagnostics: list[str] | None = None,
    ) -> ThinkingEncodeResult:
        del compat, max_tokens, max_output_tokens_cap, policy, diagnostics
        if options.enable_thinking is None:
            return ThinkingEncodeResult()
        eff = bool(options.enable_thinking)
        return ThinkingEncodeResult(
            fields={self.key: {"on": eff}},
            reasoning_active=eff,
            thinking_managed=True,
        )


def test_thinking_encoder_registry_protocol_builtins_and_thread_safety() -> None:
    """验证 ThinkingEncoder 协议、12 种内置策略零回归、自定义注册及多线程安全。"""
    reg = build_default_thinking_encoder_registry()
    expected_builtins = {
        "none",
        "deepseek_thinking",
        "qwen_chat_template",
        "dashscope",
        "zai",
        "volcengine",
        "minimax",
        "openrouter",
        "ollama",
        "openai_effort",
        "anthropic_budget",
        "gemini_budget",
    }
    assert expected_builtins.issubset(set(reg.list_names()))

    custom = _CustomThinkingEncoder("custom_think")
    assert isinstance(custom, ThinkingEncoder)
    assert not isinstance(object(), ThinkingEncoder)

    reg.register("  My_Custom  ", custom)
    assert reg.get("my_custom") is custom
    assert reg.encode_extra_body("MY_CUSTOM", True) == {"custom_think": {"on": True}}
    res = reg.encode("my_custom", ChatOptions(enable_thinking=False))
    assert res.fields == {"custom_think": {"on": False}}
    assert res.reasoning_active is False
    assert res.thinking_managed is True

    # 未注册策略安全返回空
    assert reg.get("no_such_encoder") is None
    assert reg.encode_extra_body("no_such_encoder", True) == {}
    assert reg.encode("no_such_encoder", ChatOptions(enable_thinking=True)) == ThinkingEncodeResult()

    with pytest.raises(ValueError):
        reg.register("   ", custom)
    with pytest.raises(TypeError):
        reg.register("bad", object())  # type: ignore[arg-type]

    # 验证既有 thinking_extra_body 全部私有字段零回归
    assert thinking_extra_body("deepseek-r1", True) == {"thinking": {"type": "enabled"}}
    assert thinking_extra_body("deepseek-r1", False) == {"thinking": {"type": "disabled"}}
    assert thinking_extra_body("qwen3-32b", True) == {"chat_template_kwargs": {"enable_thinking": True}}
    assert thinking_extra_body("qwen3-32b", False, provider_preset="dashscope") == {"enable_thinking": False}
    assert thinking_extra_body("glm-4.5", True) == {"thinking": {"type": "enabled"}}
    assert thinking_extra_body("doubao-seed-1-6", True, preset_compat={"thinking_control": "volcengine"}) == {
        "thinking": {"type": "enabled"}
    }
    assert thinking_extra_body("minimax-m1", True, preset_compat={"thinking_control": "minimax"}) == {
        "reasoning_split": True
    }
    assert thinking_extra_body("local-m", True, preset_compat={"thinking_control": "ollama"}) == {"think": True}
    assert thinking_extra_body("x", False, preset_compat={"thinking_control": "openrouter"}) == {
        "reasoning": {"enabled": False}
    }
    assert thinking_extra_body("o3-mini", True) == {}
    assert thinking_extra_body("claude-sonnet-4-5", True) == {}
    assert thinking_extra_body("gemini-2.5-pro", True) == {}

    # 覆写自定义 encoder_registry 透传至 thinking_extra_body
    override_reg = build_default_thinking_encoder_registry()
    override_reg.register("ollama", _CustomThinkingEncoder("ollama_v2"))
    assert thinking_extra_body(
        "local-m",
        True,
        preset_compat={"thinking_control": "ollama"},
        encoder_registry=override_reg,
    ) == {"ollama_v2": {"on": True}}

    # 验证全局注册便利函数（退出后还原）
    default_reg = get_default_thinking_encoder_registry()
    orig_ollama = default_reg.get("ollama")
    assert orig_ollama is not None
    try:
        register_thinking_encoder("test_global_custom_enc", custom)
        assert default_reg.get("test_global_custom_enc") is custom
    finally:
        with default_reg._lock:
            default_reg._encoders.pop("test_global_custom_enc", None)
        default_reg.register("ollama", orig_ollama)

    # 多线程并发注册与读取
    shared_reg = ThinkingEncoderRegistry()
    barrier = threading.Barrier(16)

    def _worker(idx: int) -> dict[str, Any]:
        barrier.wait()
        name = f"enc_{idx}"
        shared_reg.register(name, _CustomThinkingEncoder(f"k_{idx}"))
        _ = shared_reg.list_names()
        return shared_reg.encode_extra_body(name, True)

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(_worker, range(16)))
    assert len(results) == 16
    assert len(shared_reg.list_names()) == 16
    assert (
        DEFAULT_CAPABILITY_REGISTRY.thinking_extra_body(
            "local-m", True, preset_compat={"thinking_control": "ollama"}
        )
        == {"think": True}
    )


def test_thinking_encoders_in_protocol_assembly_zero_regression() -> None:
    """验证 OpenAI / Anthropic / Google 适配器委托注册表后请求体与诊断零回归。"""
    msg = [LlmMessage.text("user", "hi")]

    # OpenAI completions: zai clear_thinking + reasoning_effort
    zai_req = assemble_chat_request(
        provider=ProviderConfig(id="zai", base_url="https://open.bigmodel.cn/api/paas/v4"),
        model=ModelSpec(
            id="zai/glm",
            provider="zai",
            model_name="glm-4.5",
            kind="chat",
            api="openai-completions",
            compat={"thinking_control": "zai"},
        ),
        messages=msg,
        options=ChatOptions(enable_thinking=True, clear_thinking=False, reasoning_effort="high"),
    )
    assert zai_req.body["thinking"] == {"type": "enabled", "clear_thinking": False}
    assert zai_req.body["reasoning_effort"] == "high"

    # Qwen chat_template + preserve_thinking
    qwen_req = assemble_chat_request(
        provider=ProviderConfig(id="vllm", base_url="http://localhost:8000/v1"),
        model=ModelSpec(
            id="vllm/qwen",
            provider="vllm",
            model_name="qwen3-32b",
            kind="chat",
            api="openai-completions",
            compat={"thinking_control": "qwen_chat_template"},
        ),
        messages=msg,
        options=ChatOptions(enable_thinking=True, preserve_thinking=True, reasoning_effort="medium"),
    )
    assert qwen_req.body["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True}
    assert qwen_req.body["reasoning_effort"] == "medium"

    # DashScope budget
    ds_req = assemble_chat_request(
        provider=ProviderConfig(id="ds", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"),
        model=ModelSpec(
            id="ds/qwen",
            provider="ds",
            model_name="qwen3-32b",
            kind="chat",
            api="openai-completions",
        ),
        messages=msg,
        options=ChatOptions(thinking_budget_tokens=2048),
    )
    assert ds_req.body["enable_thinking"] is True
    assert ds_req.body["thinking_budget"] == 2048

    # OpenRouter effort & enabled
    or_effort = assemble_chat_request(
        provider=ProviderConfig(id="or", base_url="https://openrouter.ai/api/v1"),
        model=ModelSpec(
            id="or/m",
            provider="or",
            model_name="some-model",
            kind="chat",
            api="openai-completions",
            compat={"thinking_control": "openrouter"},
        ),
        messages=msg,
        options=ChatOptions(reasoning_effort="low"),
    )
    assert or_effort.body["reasoning"] == {"effort": "low"}

    # Anthropic budget clamping + max_tokens raise
    anth_req = assemble_chat_request(
        provider=ProviderConfig(id="anth", base_url="https://api.anthropic.com"),
        model=ModelSpec(
            id="anth/claude",
            provider="anth",
            model_name="claude-sonnet-4-5",
            kind="chat",
            api="anthropic-messages",
        ),
        messages=msg,
        options=ChatOptions(enable_thinking=True, thinking_budget_tokens=512, max_tokens=500),
    )
    assert anth_req.body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert anth_req.body["max_tokens"] == 2048
    assert any("clamped_min_anthropic_thinking_budget" in d for d in anth_req.diagnostics)
    assert any("raised_anthropic_max_tokens" in d for d in anth_req.diagnostics)

    # Anthropic unsatisfiable cap <= 1024
    anth_low_cap = assemble_chat_request(
        provider=ProviderConfig(id="anth", base_url="https://api.anthropic.com"),
        model=ModelSpec(
            id="anth/claude",
            provider="anth",
            model_name="claude-sonnet-4-5",
            kind="chat",
            api="anthropic-messages",
            max_output_tokens=1024,
        ),
        messages=msg,
        options=ChatOptions(enable_thinking=True, thinking_budget_tokens=2048),
    )
    assert "thinking" not in anth_low_cap.body
    assert any("anthropic_thinking_budget_unsatisfiable:1024" in d for d in anth_low_cap.diagnostics)

    # Google Gemini thinkingConfig (level & budget & off)
    gem_off = assemble_chat_request(
        provider=ProviderConfig(id="g", base_url="https://generativelanguage.googleapis.com/v1beta"),
        model=ModelSpec(id="g/m", provider="g", model_name="gemini-2.5-pro", kind="chat", api="google-genai"),
        messages=msg,
        options=ChatOptions(enable_thinking=False),
    )
    assert gem_off.body["generationConfig"]["thinkingConfig"] == {"includeThoughts": False, "thinkingBudget": 0}

    gem_level = assemble_chat_request(
        provider=ProviderConfig(id="g", base_url="https://generativelanguage.googleapis.com/v1beta"),
        model=ModelSpec(
            id="g/m",
            provider="g",
            model_name="gemini-2.5-pro",
            kind="chat",
            api="google-genai",
            compat={"uses_thinking_level": True},
        ),
        messages=msg,
        options=ChatOptions(reasoning_effort="high"),
    )
    assert gem_level.body["generationConfig"]["thinkingConfig"] == {"includeThoughts": True, "thinkingLevel": "HIGH"}


def test_budget_ledger_store_bounded_dedup_strict_cap_and_shared_guards() -> None:
    """验证 BudgetLedgerStore 严格防超限扣费、有界淘汰、reset 与跨 Guard 实例共享账本。"""
    with pytest.raises(ValueError):
        InMemoryBudgetLedgerStore(max_seen_charge_ids=0)
    with pytest.raises(ValueError):
        InMemoryBudgetLedgerStore(max_seen_charge_ids=True)

    store = InMemoryBudgetLedgerStore(max_seen_charge_ids=2)
    assert isinstance(store, BudgetLedgerStore)

    # 默认 record_on_exceed=False：超限拒绝扣费且不登记 charge_id
    r1 = store.try_record(60, 0.6, 1, 40, 20, 0, 0, charge_id="c1", max_tokens=100, max_usd=1.0, max_calls=5)
    assert r1.applied is True and r1.deduplicated is False and r1.state.tokens_used == 60

    r_over = store.try_record(50, 0.1, 1, 30, 20, 0, 0, charge_id="c_over", max_tokens=100, max_usd=1.0, max_calls=5)
    assert r_over.applied is False
    assert r_over.deduplicated is False
    assert r_over.exceeded_dimension == "tokens"
    assert store.get_state().tokens_used == 60  # 未扣费

    # 重复 c1 幂等忽略并刷新 LRU 顺序
    r1_dup = store.try_record(60, 0.6, 1, 40, 20, 0, 0, charge_id="c1", max_tokens=100, max_usd=1.0, max_calls=5)
    assert r1_dup.applied is False and r1_dup.deduplicated is True
    assert store.get_state().tokens_used == 60

    # 添加 c2 达容量 2；再访问 c1 使其变为最近使用；添加 c3 应淘汰最旧的 c2
    r2 = store.try_record(10, 0.1, 1, 5, 5, 0, 0, charge_id="c2", max_tokens=100, max_usd=1.0, max_calls=5)
    assert r2.applied is True and store.get_state().tokens_used == 70
    _ = store.try_record(10, 0.1, 1, 5, 5, 0, 0, charge_id="c1", max_tokens=100, max_usd=1.0, max_calls=5)
    r3 = store.try_record(10, 0.1, 1, 5, 5, 0, 0, charge_id="c3", max_tokens=100, max_usd=1.0, max_calls=5)
    assert r3.applied is True and store.get_state().tokens_used == 80

    # c1 仍在窗口内（去重），c2 已被淘汰（会重新记账）
    r1_still_seen = store.try_record(10, 0.0, 0, 0, 0, 0, 0, charge_id="c1", max_tokens=100)
    assert r1_still_seen.deduplicated is True and store.get_state().tokens_used == 80
    r2_evicted = store.try_record(5, 0.0, 0, 0, 0, 0, 0, charge_id="c2", max_tokens=100)
    assert r2_evicted.applied is True and store.get_state().tokens_used == 85

    store.reset()
    assert store.get_state() == BudgetLedgerState()

    # 线上 Serving 与离线 Evolve 共享同一 InMemoryBudgetLedgerStore
    shared_ledger = InMemoryBudgetLedgerStore(max_seen_charge_ids=100)
    serving_guard = EvolveBudgetGuard(max_tokens=100, max_calls=4, ledger_store=shared_ledger)
    evolve_guard = EvolveBudgetGuard(max_tokens=100, max_calls=4, ledger_store=shared_ledger)
    assert serving_guard.ledger_store is shared_ledger
    assert evolve_guard.ledger_store is shared_ledger

    serving_guard.record(TokenUsage(prompt_tokens=40, completion_tokens=20), charge_id="shared-1")
    # 另一实例重放同一 charge_id 不双计
    assert (
        evolve_guard.record(TokenUsage(prompt_tokens=40, completion_tokens=20), charge_id="shared-1").tokens_used == 60
    )
    # 另一实例新增 50 触发共享熔断
    with pytest.raises(BudgetExceededError) as exc_info:
        evolve_guard.record(50, charge_id="shared-2")
    assert exc_info.value.snapshot.exceeded_dimension == "tokens"
    assert serving_guard.snapshot().is_exceeded is True
    with pytest.raises(BudgetExceededError):
        serving_guard.assert_within_budget()

    # 非法 ledger_store 类型拒绝
    with pytest.raises(TypeError):
        EvolveBudgetGuard(ledger_store=object())  # type: ignore[arg-type]

    # 自定义外部 BudgetLedgerStore 窄端口（仅实现 Protocol 3 方法，无 record_on_exceed）
    class _CustomStrictStore:
        def __init__(self) -> None:
            self.state = BudgetLedgerState()
            self.seen: set[str] = set()

        def get_state(self) -> BudgetLedgerState:
            return self.state

        def try_record(
            self,
            delta_tokens: int,
            delta_usd: float,
            delta_calls: int,
            delta_prompt: int,
            delta_completion: int,
            delta_cached: int,
            delta_reasoning: int,
            *,
            charge_id: str | None = None,
            max_tokens: int | None = None,
            max_usd: float | None = None,
            max_calls: int | None = None,
        ) -> BudgetLedgerRecordResult:
            del delta_prompt, delta_completion, delta_cached, delta_reasoning, max_usd, max_calls
            if charge_id and charge_id in self.seen:
                return BudgetLedgerRecordResult(state=self.state, applied=False, deduplicated=True)
            if max_tokens is not None and self.state.tokens_used + delta_tokens > max_tokens:
                return BudgetLedgerRecordResult(
                    state=self.state,
                    applied=False,
                    deduplicated=False,
                    exceeded_dimension="tokens",
                )
            self.state = BudgetLedgerState(
                tokens_used=self.state.tokens_used + delta_tokens,
                cost_usd=self.state.cost_usd + delta_usd,
                calls_used=self.state.calls_used + delta_calls,
            )
            if charge_id:
                self.seen.add(charge_id)
            return BudgetLedgerRecordResult(state=self.state, applied=True)

        def reset(self) -> None:
            self.state = BudgetLedgerState()
            self.seen.clear()

    ext_store = _CustomStrictStore()
    ext_guard = EvolveBudgetGuard(max_tokens=50, ledger_store=ext_store)  # type: ignore[arg-type]
    assert ext_guard.record(30, charge_id="e1").tokens_used == 30
    assert ext_guard.record(30, charge_id="e1").tokens_used == 30
    with pytest.raises(BudgetExceededError) as ext_exc:
        ext_guard.record(25, charge_id="e2")
    assert ext_exc.value.snapshot.exceeded_dimension == "tokens"
    assert ext_store.get_state().tokens_used == 30
    # 守卫层必须锁存熔断维度，防止后续小额调用穿透旧 1.x 自定义账本
    with pytest.raises(BudgetExceededError) as ext_latched:
        ext_guard.record(5, charge_id="e3")
    assert ext_latched.value.snapshot.exceeded_dimension == "tokens"
    assert ext_store.get_state().tokens_used == 30


def test_budget_ledger_custom_record_on_exceed_heterogeneous_and_lru_rebound() -> None:
    """回归 R14-PY-P1-03/P1-04/P2-03：自定义新协议账本、异构限额共享隔离与 LRU 淘汰复扣边界。"""

    class _CustomFullLedger:
        def __init__(self) -> None:
            self.state = BudgetLedgerState()
            self.seen: set[str] = set()
            self.last_record_on_exceed: bool | None = None

        def get_state(self) -> BudgetLedgerState:
            return self.state

        def try_record(
            self,
            delta_tokens: int,
            delta_usd: float,
            delta_calls: int,
            delta_prompt: int,
            delta_completion: int,
            delta_cached: int,
            delta_reasoning: int,
            *,
            charge_id: str | None = None,
            max_tokens: int | None = None,
            max_usd: float | None = None,
            max_calls: int | None = None,
            record_on_exceed: bool = False,
        ) -> BudgetLedgerRecordResult:
            del max_usd, max_calls
            self.last_record_on_exceed = record_on_exceed
            if charge_id and charge_id in self.seen:
                return BudgetLedgerRecordResult(state=self.state, applied=False, deduplicated=True)
            next_tok = self.state.tokens_used + delta_tokens
            dim: BudgetDimension | None = "tokens" if (max_tokens is not None and next_tok > max_tokens) else None
            if not record_on_exceed and dim is not None:
                return BudgetLedgerRecordResult(state=self.state, applied=False, exceeded_dimension=dim)
            self.state = BudgetLedgerState(
                tokens_used=next_tok,
                cost_usd=self.state.cost_usd + delta_usd,
                calls_used=self.state.calls_used + delta_calls,
                prompt_tokens=self.state.prompt_tokens + delta_prompt,
                completion_tokens=self.state.completion_tokens + delta_completion,
                cached_tokens=self.state.cached_tokens + delta_cached,
                reasoning_tokens=self.state.reasoning_tokens + delta_reasoning,
            )
            if charge_id:
                self.seen.add(charge_id)
            return BudgetLedgerRecordResult(state=self.state, applied=True, exceeded_dimension=dim)

        def reset(self) -> None:
            self.state = BudgetLedgerState()
            self.seen.clear()

    # 1. R14-PY-P1-03：自定义账本支持 record_on_exceed=True，完整保留超限实耗与 reasoning_tokens
    full_store = _CustomFullLedger()
    full_guard = EvolveBudgetGuard(max_tokens=100, ledger_store=full_store)
    full_guard.record(TokenUsage(prompt_tokens=60, completion_tokens=10, reasoning_tokens=5), charge_id="r1")
    assert full_store.last_record_on_exceed is True
    with pytest.raises(BudgetExceededError) as full_exc:
        full_guard.record(TokenUsage(prompt_tokens=40, completion_tokens=10, reasoning_tokens=8), charge_id="r2")
    assert full_exc.value.snapshot.tokens_used == 120
    assert full_exc.value.snapshot.reasoning_tokens == 13
    assert full_exc.value.snapshot.exceeded_dimension == "tokens"
    with pytest.raises(BudgetExceededError):
        full_guard.record(10, charge_id="r3")

    # 2. R14-PY-P1-04：异构限额共享同一账本时，紧阈值锁存绝不毒化宽阈值守卫
    shared = InMemoryBudgetLedgerStore(max_seen_charge_ids=100)
    g_wide = EvolveBudgetGuard(max_tokens=100, ledger_store=shared)
    g_tight = EvolveBudgetGuard(max_tokens=50, ledger_store=shared)
    assert g_wide.record(40, charge_id="h1").tokens_used == 40
    with pytest.raises(BudgetExceededError) as tight_exc:
        g_tight.record(20, charge_id="h2")
    assert tight_exc.value.snapshot.tokens_used == 60
    assert tight_exc.value.snapshot.exceeded_dimension == "tokens"
    assert g_tight.snapshot().is_exceeded is True
    # g_wide 仍未达 100，必须正常放行
    assert g_wide.snapshot().is_exceeded is False
    assert g_wide.assert_within_budget().tokens_used == 60
    assert g_wide.record(10, charge_id="h3").tokens_used == 70
    # g_tight 本身仍保持熔断锁存
    with pytest.raises(BudgetExceededError):
        g_tight.record(0, calls=0)

    # 3. R14-PY-P2-03：LRU 淘汰边界（max_seen_charge_ids=2 依次 a,b,c,a 得 40）
    lru_store = InMemoryBudgetLedgerStore(max_seen_charge_ids=2)
    for cid in ("a", "b", "c", "a"):
        lru_store.try_record(10, 0.0, 1, 10, 0, 0, 0, charge_id=cid, max_tokens=1000)
    assert lru_store.get_state().tokens_used == 40


def test_openai_completions_zai_tool_stream_case_insensitive() -> None:
    """回归 R14-PY-P2-02：thinking_control 大写/空白 ' ZAI ' 同样触发 tool_stream=True。"""
    req = assemble_chat_request(
        provider=ProviderConfig(id="zai", base_url="https://open.bigmodel.cn/api/paas/v4"),
        model=ModelSpec(
            id="zai/glm",
            provider="zai",
            model_name="glm-4.5",
            kind="chat",
            api="openai-completions",
            compat={"thinking_control": "zai", "zai_tool_stream": True},
        ),
        messages=[LlmMessage.text("user", "call tool")],
        tools=[{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
        options=ChatOptions(enable_thinking=True),
        stream=True,
    )
    assert req.body.get("tool_stream") is True

    # 通过自定义 CapabilityRegistry 直接验证未归一化大写 ' ZAI ' 场景
    from tidaltolabs.agent_llm.adapters.openai_completions import OpenAiCompletionsAdapter
    from tidaltolabs.agent_llm.assembly import TransformContext
    from tidaltolabs.agent_llm.capabilities import ResolvedCapability
    from tidaltolabs.agent_llm.presets import DEFAULT_PRESET_REGISTRY

    prov = ProviderConfig(id="zai", base_url="https://open.bigmodel.cn/api/paas/v4")
    mod = ModelSpec(id="zai/glm", provider="zai", model_name="glm-4.5", kind="chat", api="openai-completions")
    resolved = ResolvedCapability(
        thinking_toggle="zai",
        reasoning_field="reasoning_content",
        reasoning_fallback_into_content=False,
        input_modalities=frozenset({"text"}),
        supports_tools=True,
        supports_prefix_cache=False,
        known_defects=(),
        matched=(),
        context_window=128_000,
        compat={"thinking_control": " ZAI ", "zai_tool_stream": True},
    )
    ctx = TransformContext(
        provider=prov,
        model=mod,
        preset=DEFAULT_PRESET_REGISTRY.detect(prov),
        resolved=resolved,
        options=ChatOptions(enable_thinking=True),
        stream=True,
        api="openai-completions",
        policy="warn",
    )
    body = OpenAiCompletionsAdapter().build_request_body(
        ctx,
        [LlmMessage.text("user", "hi")],
        [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
        [],
    )
    assert body["thinking"] == {"type": "enabled"}
    assert body["tool_stream"] is True


def test_parse_config_dict_and_load_file_with_custom_preset_registry(tmp_path: Path) -> None:
    """验证 parse_config_dict / load_config_file / LlmRouter.from_dict 透传自定义 preset_registry。"""
    custom_preset = ProviderPreset(
        id="my_corp_gw",
        display_name="Corp Gateway",
        default_api="openai-completions",
        default_base_url="https://llm.corp.internal/v1",
        default_auth_type="header",
        default_auth_header="X-Corp-Key",
        default_headers={"X-Tenant": "t-1"},
        api_version_default="2026-01-01",
    )
    custom_reg = ProviderPresetRegistry((*DEFAULT_PRESET_REGISTRY.list_presets(), custom_preset))
    raw_cfg = {
        "providers": {"corp": {"preset": "my_corp_gw", "api_key": "secret"}},
        "models": {"corp/m1": {"provider": "corp", "kind": "chat", "model_name": "corp-chat"}},
        "slots": {"chat.main": {"kind": "chat", "primary": "corp/m1"}},
    }

    # 默认注册表不认识自定义预设
    assert DEFAULT_PRESET_REGISTRY.get("my_corp_gw") is None
    with pytest.raises(Exception, match="my_corp_gw"):
        parse_config_dict(raw_cfg)

    cfg = parse_config_dict(raw_cfg, preset_registry=custom_reg)
    prov = cfg.providers["corp"]
    assert prov.base_url == "https://llm.corp.internal/v1"
    assert prov.auth.type == "header"
    assert prov.auth.header_name == "X-Corp-Key"
    assert prov.default_headers == {"X-Tenant": "t-1"}
    assert prov.extra_options["api_version"] == "2026-01-01"
    assert cfg.models["corp/m1"].api == "openai-completions"

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(raw_cfg), encoding="utf-8")
    loaded = load_config_file(cfg_path, preset_registry=custom_reg)
    assert loaded.providers["corp"] == prov

    router = LlmRouter.from_dict(raw_cfg, options=RouterOptions(preset_registry=custom_reg))
    assert router.config.providers["corp"] == prov


async def test_router_ping_delegates_to_adapter_hooks() -> None:
    """验证 router._ping_pair 委托适配器 ping 钩子，无硬编码供应商分支。"""
    captured_headers: dict[str, str] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured_headers.update({k.lower(): v for k, v in req.headers.items()})
        if "anthropic.example" in req.url.host:
            return httpx.Response(200, json={"data": [{"id": "claude-sonnet-4-5"}]})
        if "gemini.example" in req.url.host:
            return httpx.Response(200, json={"models": [{"name": "models/gemini-2.5-pro"}]})
        return httpx.Response(200, json={"data": [{"id": "fallback-m"}]})

    class _CustomPingChatAdapter:
        def __init__(self) -> None:
            self.called = False

        async def stream(self, **kwargs: Any) -> Any:
            del kwargs
            if False:
                yield None

        async def complete(self, **kwargs: Any) -> Any:
            del kwargs
            raise NotImplementedError

        async def ping(
            self,
            *,
            client: Any,
            provider: ProviderConfig,
            model: ModelSpec,
            preset: Any | None = None,
            timeout_sec: float | None = None,
        ) -> PingResult:
            del client, provider, preset, timeout_sec
            self.called = True
            return PingResult(ok=True, model=model.model_name, models=("custom-ok",), model_available=True)

    custom_adapter = _CustomPingChatAdapter()
    wire_reg = WireApiRegistry()
    wire_reg.register_chat("custom-ping-api", custom_adapter)
    wire_reg.register_chat("anthropic-messages", AnthropicMessagesAdapter())
    wire_reg.register_chat("google-genai", GoogleGenAiAdapter())

    cfg = LlmKitConfig(
        providers={
            "anth": ProviderConfig(id="anth", base_url="https://anthropic.example", auth=AuthConfig(type="none")),
            "gem": ProviderConfig(id="gem", base_url="https://gemini.example/v1", auth=AuthConfig(type="none")),
            "cust": ProviderConfig(id="cust", base_url="https://custom.example/v1", auth=AuthConfig(type="none")),
        },
        models={
            "anth/c": ModelSpec(
                id="anth/c",
                provider="anth",
                model_name="claude-sonnet-4-5",
                kind="chat",
                api="anthropic-messages",
            ),
            "gem/g": ModelSpec(
                id="gem/g",
                provider="gem",
                model_name="gemini-2.5-pro",
                kind="chat",
                api="google-genai",
            ),
            "cust/x": ModelSpec(id="cust/x", provider="cust", model_name="m-x", kind="chat", api="custom-ping-api"),
            "cust/fb": ModelSpec(
                id="cust/fb",
                provider="cust",
                model_name="fallback-m",
                kind="chat",
                api="unregistered-api",
            ),
            "cust/n_dec": ModelSpec(id="cust/n_dec", provider="cust", model_name="noop-d", kind="decision", api="noop"),
            "cust/n_rr": ModelSpec(id="cust/n_rr", provider="cust", model_name="noop-r", kind="rerank", api="noop"),
        },
        slots={
            "chat.anth": SlotBinding(slot="chat.anth", kind="chat", primary="anth/c"),
            "chat.gem": SlotBinding(slot="chat.gem", kind="chat", primary="gem/g"),
            "chat.cust": SlotBinding(slot="chat.cust", kind="chat", primary="cust/x"),
            "chat.fb": SlotBinding(slot="chat.fb", kind="chat", primary="cust/fb"),
            "dec.noop": SlotBinding(slot="dec.noop", kind="decision", primary="cust/n_dec"),
            "rr.noop": SlotBinding(slot="rr.noop", kind="rerank", primary="cust/n_rr"),
        },
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        router = LlmRouter(cfg, options=RouterOptions(http_client=http, wire_registry=wire_reg))
        r_anth = await router.ping("chat.anth")
        assert r_anth.ok is True and r_anth.model_available is True
        assert captured_headers.get("anthropic-version") == "2023-06-01"

        r_gem = await router.ping("chat.gem")
        assert r_gem.ok is True and r_gem.models == ("gemini-2.5-pro",) and r_gem.model_available is True

        r_cust = await router.ping("chat.cust")
        assert custom_adapter.called is True
        assert r_cust.ok is True and r_cust.models == ("custom-ok",)

        r_fb = await router.ping("chat.fb")
        assert r_fb.ok is True and r_fb.model_available is True

        await router.aclose()
        # Noop 适配器不借用 HTTP 客户端，即使路由器已关闭仍立即返回 MODEL_NOOP
        assert (await router.ping("dec.noop")).error_code == "MODEL_NOOP"
        assert (await router.ping("rr.noop")).error_code == "MODEL_NOOP"
        assert isinstance(NoopDecisionAdapter(), object) and isinstance(NoopRerankAdapter(), object)


async def test_pool_accepts_custom_async_http_client_like() -> None:
    """验证 HttpClientPool 放宽 isinstance 检查后兼容自定义异步 HTTP 客户端桩。"""

    class _StubAsyncClient:
        def __init__(self) -> None:
            self.is_closed = False
            self.close_calls = 0

        async def aclose(self) -> None:
            self.is_closed = True
            self.close_calls += 1

    stub_check = _StubAsyncClient()
    assert isinstance(stub_check, AsyncHttpClientLike)
    assert isinstance(httpx.AsyncClient(), AsyncHttpClientLike)
    assert not isinstance(object(), AsyncHttpClientLike)

    prov = ProviderConfig(id="p", base_url="https://stub.example/v1", auth=AuthConfig(type="none"))

    # 1. 非池化模式（loop_isolated_clients=False）
    created_plain: list[_StubAsyncClient] = []

    def _plain_factory(_p: ProviderConfig) -> _StubAsyncClient:
        c = _StubAsyncClient()
        created_plain.append(c)
        return c

    pool_plain = HttpClientPool(
        get_provider=lambda pid: prov if pid == "p" else None,
        http_client_factory=_plain_factory,
    )
    async with pool_plain.borrow(prov) as borrowed:
        assert borrowed is created_plain[0]
        assert not borrowed.is_closed
    assert created_plain[0].is_closed is True
    assert created_plain[0].close_calls == 1

    # 2. loop_isolated_clients=True 模式（同 loop 复用 + aclose 回收）
    created_iso: list[_StubAsyncClient] = []

    def _iso_factory(_p: ProviderConfig) -> _StubAsyncClient:
        c = _StubAsyncClient()
        created_iso.append(c)
        return c

    pool_iso = HttpClientPool(
        get_provider=lambda pid: prov if pid == "p" else None,
        http_client_factory=_iso_factory,
        loop_isolated_clients=True,
    )
    async with pool_iso.borrow(prov) as c1:
        assert c1 is created_iso[0]
    async with pool_iso.borrow(prov) as c2:
        assert c2 is created_iso[0]
    assert len(created_iso) == 1
    assert not created_iso[0].is_closed
    await pool_iso.aclose()
    assert created_iso[0].is_closed is True
    assert created_iso[0].close_calls == 1
