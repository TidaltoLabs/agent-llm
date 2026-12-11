# CHANGELOG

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
