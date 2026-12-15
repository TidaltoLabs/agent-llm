# agent-llm 跨仓对接与集成指南

本文档阐述 `agent-llm` 如何作为底层模型能力网关与 `agent-kit` 各上层包及外部推理网关协作。

---

## 1. 上下游职责边界

```mermaid
flowchart LR
    LL["agent-llm (L0 模型路由与多协议装配)"]
    AC["agent-core (水平触发内核 / 预算控制)"]
    AR["agent-runtime (配置生命周期 / 审计归档)"]
    PL["agent-plugins (安全分类 / 评测 / 报告写作)"]

    AC -- "resolve_context_window / chat().stream / run_judgment" --> LL
    AR -- "File/CallbackConfigSource reload / aclose / model_slot 审计" --> LL
    PL -- "decision() / embedding() / rerank()" --> LL
```

---

## 2. 与 `agent-core` 对接

- **预算调谐与窗口真源（Zero Private Penetration）**：
  - `agent-core` 的 `ContextBudgetReconciler` **严禁读取 `LlmRouter._slot_overrides` 私有属性**；必须直接调用 `llm_router.resolve_context_window(slot, default=...)`（若 `TurnSpec.context_window` 未显式覆盖），并在结合 `StepOptionsContext` 或 `router.override_slot` 临时切模时自动获取正确上下文窗口。
- **推理阶段调用（`CallLlmPhaseHandler`）**：
  - 使用 `router.chat(slot).stream(messages, tools=tools, options=options)` 消费标准化 `ChatStreamChunk`。
  - 工具调用前向模型回传历史时，若处于多步工具循环且未切换模型，透传 `thinking_signature` 与 `thinking` 块，避免 DeepSeek/Kimi/GLM/Claude 在多轮工具循环报错。
- **动态模型切换与子代理特化**：
  - 主/从 Agent 允许绑定不同 `model_slot`（例如主 Agent 使用强推理大模型，某个专项 `Subagent` 使用高并发小模型）；若共享前置历史且跨模型切换，必须经过 `prepare_handoff_messages(...)` 清洗。
- **结构化评审与护栏**：
  - `agent-core` 意图路由与退出门禁直接调用 `router.decision(slot).decide(...)` 或 `run_judgment(...)`，并把 `DecisionResult` 元数据写入 `DecisionTelemetry`。

---

## 3. 与 `agent-runtime` 对接

- **应用生命周期管理**：
  - 宿主在 FastAPI `lifespan` 启动期构造 `LlmRouter`（支持 `FileConfigSource` 监听热更或 `CallbackConfigSource` 对接配置库），关闭期调用 `await router.aclose()` 优雅等待正在进行中的流并回收 `httpx.AsyncClient` 连接池。
- **审计字段对齐**：
  - `agent-runtime` 从 `TurnAuditRecord` / `DonePayload.usage` 记录当前 `model_slot`、`provider_id` 及 `TokenUsage.cached_tokens` 命中率。

---

## 4. 对接私有推理网关（vLLM / SGLang / SystemOne）最佳实践

1. **私有 Qwen3 / vLLM 思维开关切换**：
   - 使用 `preset: "vllm"` 或 `"sglang"`，`qwen*` 系列模型会自动匹配 `thinking_toggle="qwen_chat_template"`（注：早期名称 `qwen_vllm` 已在 `1.0.0b6` 起移除）。
   - 向 `ChatOptions(enable_thinking=False)` 传入开关时，`agent-llm` 自动向请求体写入 `chat_template_kwargs: {"enable_thinking": False}`。
2. **自定义 System One 网关对接**：
   - 若私有网关路径不是标准的 `/v1/systemone`，在 `ModelSpec.compat` 中配置 `"endpoint_path": "/custom/systemone"` 即可覆盖，不修改任何代码。
   - 若上游只实现了简易评分而未返回 `diagnostics` 字典，确保 `model.compat` 不要求强诊断（默认仅 `diag_raw` 存在时才参与 `label_mass` 判定）。
3. **上线前窗口验真**：
   - 对私有部署的大窗口量化模型，上线前运行一次 `probe_context_window` 校验真实召回极限，并将稳妥阈值填入 `TurnSpec` 或 `ModelSpec.context_window`。
