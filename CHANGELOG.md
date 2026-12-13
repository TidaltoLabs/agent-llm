# CHANGELOG

## [0.3.0] - 2026-12-13

### 新增与改进
- **声明式模型能力注册表（`capabilities.py`）**：新增 `ModelCapability`、`ResolvedCapability`、`ModelCapabilityRegistry`（精确行 > 更长前缀 > 保守 32K 兜底）、`thinking_extra_body()`（统一翻译 `deepseek` 与 `qwen` 思考开关协议）及 `strip_thinking_keys()`（防配置级 `extra_body` 漂移）；
- **统一多模态内容块与跨模型 Handoff（`handoff.py`）**：`LlmContentBlock` 扩展支持 `audio` / `file`，补全四大协议转换器多模态投影；新增类 `pi-ai` 的 `prepare_handoff_messages()` 处理跨模型切换时的异构 `thinking`/`signature` 安全剥离、`tool_call_id` 合法化映射与不支持模态降级策略；
- **多协议适配器对齐**：`OpenAiCompletionsAdapter` 支持 `thinking_control="auto"` 自动查表与受控空 `content` 推理兜底；`GoogleGenAiAdapter` 支持 `thinkingConfig` 与 `thought` 分块分离；`CohereRerankAdapter` 兼容 `data` 响应变体；`streaming.py` 导出 `MALFORMED_ARGS_KEYS` 与 `is_malformed_tool_args()`；
- **运行时模型切换一等公民原语（`LlmRouter`）**：新增 `switch_slot()`、`override_slot()`（`ContextVar` 并发隔离）、`list_models()`、`list_slots()` 与 `resolve_capability()`。

## [0.2.0] - 2026-12-11

### 新增与修复
- 修复 `SystemOneAdapter` 兼容 vLLM D3 `/v1/systemone` 协议：请求体默认携带 `"model"`（受 `DecisionCompat.include_model_in_body` 控制），响应兼容解析顶层 `diagnostics[qname]`，支持 `require_diagnostics` 严检模式、`timeout_sec` 覆盖与精确 HTTP 状态码映射；
- 新增 `LlmRouter.ping(slot)` 及 Chat/Decision 客户端 `ping()` 方法与 `PingResult`，支持 `/models` 只读探活并正确消重 `/v1` 前缀；
- 强化 `OpenAiCompletionsAdapter._extract_usage` 对 `prompt_cache_hit_tokens` 与 `[0, prompt_tokens]` 钳位的兼容。

## [0.1.0] - 2026-12-10

### 新增
- 初始化 `tidaltolabs-agent-llm`，落地类 `pi-ai` 的 `Wire API × ProviderConfig × ModelSpec + SlotBinding` 统一三层架构；
- 统一纳管 `chat`（`openai-completions` / `openai-responses` / `anthropic-messages` / `google-genai`）、`decision`（`systemone` / `chat-structured-decision` / `noop`）、`embedding`（`openai-embeddings`）、`rerank`（`cohere-rerank` / `noop`）；
- 支持跨供应商无损上下文切换、`FileConfigSource`/`CallbackConfigSource` 热重载与槽位级降级及 Fail-Open。
