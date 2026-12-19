# CHANGELOG

## [1.0.0] - 2026-12-19

- **正式版 GA 发布**：基于 `v1.0.0-rc.3` 稳定基线正式升版至 `1.0.0`（PyPI `1.0.0`），保留 `LlmRouter` 协同池化、`aclose_current_loop()`、跨线程 ACM 退栈与 `httpx>=0.27,<1.0` 约束。

## [1.0.0-rc.3] - 2026-12-19

- 修复 `LlmRouter._borrow_http_client` 覆盖已关闭 `existing` 客户端时未退出 `_client_exit_cbs` ACM 的泄漏问题（有在途借用移入 `_retired_clients`，无在途锁外安全退出）。
- 修复 `_schedule_loop_close` 判定与 `_enqueue()` 门控：即使 `client.is_closed` 为真，只要仍挂有 ACM 退出回调就必须调度原 loop 退出。
- 收紧 `httpx>=0.27,<1.0` 主版本上界；全 8 仓锁步对齐 `v1.0.0-rc.3`（PyPI `1.0.0rc3`）。

## [1.0.0-rc.2] - 2026-12-19

- 支持 `LlmRouter(http_client_factory=..., loop_isolated_clients=True)` 协同池化与普通 `httpx.AsyncClient` / ACM 双形态工厂兼容。
- 修复工厂异步创建期间并发 `reload()` 未二次校验当前 `provider` 配置导致的旧客户端污染隐患。
- 修复客户端被外部提前关闭时跳过 `_client_exit_cbs` 退栈回调的泄漏风险并补齐单测。

## [1.0.0-rc.1] - 2026-12-18

- 依 `TidaltoLabs/agent-kit` 全生态锁步冻结公开 API 并升级至 `1.0.0rc1`（`v1.0.0-rc.1`）。

## [1.0.0-beta.12] - 2026-12-18

### 新增与优化
- **`SupportsJudgmentRouter` Protocol 与 `run_judgment()` 鸭子类型防御**：公开导出 `SupportsJudgmentRouter` 协议；`run_judgment()` 对未实现 `chat_by_model` / `resolve_capability` / `retry_policy` 的自定义 `LlmBridge` 或精简桩路由提供安全 `getattr` 回落（默认 32K 输出上限，避免异常分支抛 `AttributeError` 掩盖原始异常）；
- **对称 `disable_retry` 签名探测**：通过 `_client_accepts_disable_retry()` 采用 `inspect.signature` 探测客户端 `complete()` 是否接收 `disable_retry`（不再仅判断 `RoutedChatClient` 实例），与 `decide_via_chat_client` 保持一致；
- 依全生态锁步统一升版至 `1.0.0b12`（`v1.0.0-beta.12`）。

## [1.0.0-beta.11] - 2026-12-17

### 新增与优化
- **`LlmRouter.aclose_current_loop()`**：支持短生命周期 `asyncio.run()` 宿主在当前运行事件循环退出前于同循环内安全关闭并移除隔离连接池（在途客户端安全转入退役池并在归还后释放、同时顺带清理已结束循环残留）；
- 明确区分 `http_client_factory`（短生命周期循环首选）与 `loop_isolated_clients=True`（多线程独立长驻循环首选）的文档与选型说明；
- 依全生态锁步统一升版至 `1.0.0b11`（`v1.0.0-beta.11`）。

## [1.0.0-beta.10] - 2026-12-17

### 新增与优化
- **`RoutedChatClient.stream()` 参数对称**：新增与 `complete()` 一致的 `disable_retry: bool = False`，关闭单模型传输重试同时保留降级链；
- **`ChatStructuredDecisionAdapter` 轻量调用**：`decide()` 支持 `client`/`provider` 均传 `None`（由 `router_resolver` 驱动），新增公开纯辅助函数 `decide_via_chat_client()`；
- **多事件循环与并发连接池**：`LlmRouter` 新增 `http_client_factory`（同步透传 `from_dict` / `from_file` / `from_source`）与 `loop_isolated_clients: bool`（`threading.RLock` 并发保护、主动淘汰已关闭循环、跨活跃循环安全异步关闭调度），覆盖 Celery Worker 等短生命周期循环场景；
- 依全生态锁步统一升版至 `1.0.0b10`（`v1.0.0-beta.10`）。

## [1.0.0-beta.9] - 2026-12-17

### 版本同步
- 依 `TidaltoLabs/agent-kit` 全生态严格锁步发版纪律，随 `v1.0.0-beta.9`（PEP 440 `1.0.0b9`）全仓统一升版对齐。

## [1.0.0-beta.8] - 2026-12-15

### 版本同步
- 依 `TidaltoLabs/agent-kit` 全 8 仓严格锁步发版纪律，与 `v1.0.0-beta.8`（PEP 440 `1.0.0b8`）全生态锁步对齐（无新增运行时破坏性变更）。

## [1.0.0-beta.6] - 2026-12-14

### 破坏性清理与 RC API 冻结准备
- **移除未消费抽象与历史兼容补丁**：
  - 删除 `ChatCompat` / `DecisionCompat` / `EmbeddingCompat` / `RerankCompat` 数据类及其 `__init__` 导出；
  - `ModelSpec.context_window` 与 `ModelSpec.max_output_tokens` 默认值改为 `None`（消除 `128_000` / `16_384` 哨兵值比较），`parse_config_dict` 停止将窗口与输出上限回填至 `compat` 字典；
  - 新增 `WindowSource = "explicit"`，当通过 `compat` 或 `ModelSpec` 显式声明窗口时标记为 `"explicit"`；
  - 清理 `qwen_vllm` 兼容别名（统一使用 `qwen_chat_template`）、`OpenAiCompletionsAdapter._resolve_capability` / `_build_body`、`MALFORMED_ARGS_KEYS` 中的 `__malformed_arguments__` 以及 `RoutedDecisionClient.decide` / `run_judgment` 的 `inspect.signature` 反射兼容。
- **公开强类型路由与窗口解析接口**：
  - 将 `RoutedChatClient`、`RoutedDecisionClient`、`RoutedEmbeddingClient`、`RoutedRerankClient` 及 `AuthType`、`MessageRole` 纳入 `__all__` 正式导出；
  - `RoutedChatClient.complete` 公开参数 `disable_retry: bool = False`（取代 `_skip_retry`）；
  - `LlmRouter` 新增公开方法 `resolve_context_window(target, *, is_slot=True, default=None)`，供上层内核统一查询模型上下文窗口，避免跨包探测 `_slot_overrides` 私有字段。

## [1.0.0-beta.5] - 2026-12-14

### 新增与架构升级
- **双正交注册表与四层确定性解析（`presets.py` / `capabilities.py`）**：
  - 新增 `ProviderPreset` / `ProviderPresetRegistry` / `DEFAULT_PRESET_REGISTRY`，内置 16 个中/英文主流网关预设（`openai`、`anthropic`、`google`、`openrouter`、`azure`、`ollama`、`vllm`、`sglang`、`deepseek`、`dashscope`、`zhipu`、`moonshot`、`minimax`、`volcengine`、`siliconflow`、`generic`）及 `ProviderConfig.from_preset()`；
  - 升级 `ModelCapabilityRegistry.resolve()` 实现 `API 基线 -> 通用模型规则 -> 预设×模型特化规则 -> 显式 ModelSpec.compat` 四层叠加覆盖，扩展 `DEFAULT_MODEL_CAPABILITIES`（覆盖 GPT-4o/5/o3、Claude 3.7/4、Gemini 2.5/3、DeepSeek R1/V3.2、Qwen 2.5/3/Plus/Max、GLM-4.5/5、Kimi K2.5、MiniMax M2、Doubao 1.5 等），严守通用 `qwen` 的 `qwen_chat_template` + `reasoning_content` 与未知模型 `32_000` 窗口兜底；
- **五步统一请求装配引擎（`assembly.py`）与跨协议标准化适配（`adapters/` / `handoff.py` / `types.py`）**：
  - 新增 `assemble_chat_request()`、`prepare_messages_for_target()`、`RequestTransform` / `RequestTransformRegistry`（内置 `kimi_named_tool_choice`、`glm_disable_thinking_fallback`、`azure_deployment_url`），支持分级参数治理（`UnsupportedParamPolicy`：`warn` / `drop` / `raise`）与未知模型按原生 Wire API 零污染兜底发送；
  - 新增 `NormalizedFinishReason`（`normalize_finish_reason()`）、`TokenUsage.reasoning_tokens`、`ChatResponse.to_assistant_message()` 与 `thinking_signature` / `thought_signatures` 双向保真与跨模型安全剥离；
  - `LlmRouter` 新增 `explain_model()` 与 `assemble_chat_request()` 零网络干跑自证入口。

## [1.0.0-beta.4] - 2026-12-13

### 修复与加固
- **Qwen 思维链契约坚守**：严格保持 Qwen `reasoning_field="reasoning_content"` 与 `reasoning_extract="auto"`，移除 OpenAI 兼容层 Qwen 分支的冗余 `top_k` 注入并补捕流式读取 `httpx.StreamError`；
- **模型窗口与决策可靠性**：`LlmRouter.resolve_capability()` 合并 `_slot_overrides`（`ContextVar`）与显式 `ModelSpec` 字段；`SystemOneAdapter` 强制 `uncertain = bool(raw.get("uncertain", False)) or (not healthy)`；`run_judgment` 消除多层级指数退避放大。

## [1.0.0-beta.3] - 2026-12-13

### 发布与工程基线
- 随 `TidaltoLabs/agent-kit` 全生态统一发布 `v1.0.0-beta.3`（PEP 440 `1.0.0b3`），功能实现与 `v1.0.0-beta.2` 保持一致；
- CI `release.yml` 显式开启 PyPI OIDC PEP 740 `attestations: true`，并为 wheel 隔离烟雾测试增加 `--refresh`。

## [1.0.0-beta.2] - 2026-12-13

### 新增与修复
- **路由器热重载与重试语义加固（`router.py` / `retry.py` / `adapters/base.py`）**：
  - `LlmRouter.reload()` 新增连接池引用计数与延迟退役机制（`_inflight_counts` + `_retired_clients`），并发在途流式请求不断流，`aclose()` 一并收口释放全部退役客户端；
  - `RetryPolicy` 新增可控抖动系数 `jitter_ratio` 与 `respect_retry_after` 响应头退避；`is_retryable_error()` 将 HTTP `408` 纳入默认重试码，确保 `retryable=False` 确定性 `LlmError` 绝不误重试，而传输超时/断连（`LLM_TIMEOUT` / `LLM_NETWORK_ERROR`）在自定义收窄 `retry_status_codes` 下仍可重试；
  - 所有适配器统一调用 `raise_for_http_error_async()` 先异步读取流式错误体再抛出 `LlmError`；
- **多协议适配器与消息兼容加固（`adapters/` / `handoff.py` / `types.py` / `capabilities.py` / `probe.py`）**：
  - `coerce_llm_message()` 剥离 OpenAI `file_data` 已有 `data:<mime>;base64,` 前缀防往返双重包装，非字典 `tool_calls.arguments` 保留 `{"_raw": ...}`；
  - `AnthropicMessagesAdapter` 在流式截断未发 `content_block_stop` 时自动 flush 未闭合 `tool_use` 块，非流式非字典 `input` 保留 `_raw`，兼容连续 `tool` 消息合并与 `cache_creation_input_tokens`；`to_anthropic_messages()` 合并连续同角色消息防止角色交替校验失败；
  - `OpenAiResponsesAdapter` 修复 `response.incomplete` 缺少 `status` 字段时的截断原因提取；`ChatStructuredDecisionAdapter` 对 `confidence=0.0` 及非法非数值置信度容错；
  - `normalize_model_name()` 剥离 `org/` 命名空间前缀、`is_malformed_tool_args()` 覆盖多类畸形参数、`probe_context_window()` 严格隔离测试主模型避免误切 fallback。

## [1.0.0-beta.1] - 2026-12-13

### 新增与改进
- **声明式判断型单步调用契约（`judgment.py`）**：新增 `JudgmentSpec`（强制声明无默认 `failure_policy` 与正整数 `max_tokens`，禁止 `fail_closed` 声明 `fallback`）、`Verdict`、`JudgmentInput`、`JudgmentResult`、`build_judgment_messages()`（恒产 2 条消息避免历史对话诱发接话）、`pick_forced_tool_call()`（单工具名漂移容错）与 `run_judgment()`（有界语义重试与状态回调）；
- **传输层退避与截断翻倍重试（`retry.py` & `LlmRouter`）**：新增 `RetryPolicy`、`is_retryable_error()`（429/5xx/超时/传输重试，普通 4xx 绝不重试）、`run_with_transient_retry()`、`is_truncated()`（同步识别 `finish_reason` 与 `completion_tokens >= max_tokens` 以捕获 `tool_calls` 截断）与 `complete_with_truncation_retry()`；`LlmRouter` 支持同模型指数退避后再切换降级链，流式已吐字后绝不静默切换拼接；
- **双口令真实上下文窗口探针（`probe.py`）**：新增 `build_window_probe_messages()` 与 `probe_context_window()`（开头+正中双随机口令识别静默截中间 + 时间戳种子破缓存 + 关思考），用于校准 `ModelCapabilityRegistry`；
- **预发布流水线支持**：升级版本为 `1.0.0b1`（对应 tag `v1.0.0-beta.1`），`.github/scripts/release_check.py` 与工作流支持预发布版本校验与 GitHub Prerelease。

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
