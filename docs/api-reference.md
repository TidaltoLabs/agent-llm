# agent-llm 完整 API 与参数参考

本文档列出 `tidaltolabs-agent-llm==1.0.0b8` 的核心配置模型、消息与参数类型、`LlmRouter` 路由方法、内置预设/模型能力矩阵、装配/决策/重试/探针工具及异常体系。

---

## 1. 配置与数据模型 (`types.py`, `config.py`)

### 1.1 `AuthConfig` / `ProviderConfig` / `ModelSpec` / `SlotBinding` / `LlmKitConfig`

| 类名 | 字段与类型 | 默认值 | 说明 |
|---|---|---|---|
| `AuthConfig` | `type: Literal['none','bearer','header','query']` | `'bearer'` | 鉴权传输方式（提供 `.build_headers()` 与 `.build_query_params()`） |
| | `token: str` | `""` | API 密钥 / 令牌 |
| | `header_name: str` | `'Authorization'` | 当 `type='header'` 时自定义头名称 |
| | `query_param: str` | `'key'` | 当 `type='query'` 时查询参数名 |
| `ProviderConfig` | `id: str` | 必填 | 供应商唯一标识（另提供类方法 `.from_preset(preset_id, *, api_key='', id=None, base_url=None, timeout_ms=60000, default_headers=None, proxy_url=None, api_version=None)`） |
| | `base_url: str` | 必填 | API 基础地址 |
| | `auth: AuthConfig` | `AuthConfig()` | 鉴权配置 |
| | `timeout_ms: int` | `60000` | 单次 HTTP 请求超时（毫秒） |
| | `default_headers: dict[str, str]` | `{}` | 附加默认请求头 |
| | `proxy_url: str \| None` | `None` | HTTP 代理地址 |
| | `preset: str \| None` | `None` | 显式绑定预设 ID（如 `'dashscope'`、`'azure'`） |
| | `extra_options: dict[str, Any]` | `{}` | 厂商特定选项（如 `api_version`、`organization`） |
| `ModelSpec` | `id: str` | 必填 | 模型逻辑 ID |
| | `provider: str` | 必填 | 关联的 `ProviderConfig.id` |
| | `model_name: str` | 必填 | 实际传给上游 Wire API 的模型名 |
| | `kind: Literal['chat','decision','embedding','rerank']` | 必填 | 模型类别 |
| | `api: str` | 必填 | Wire API 标识符 |
| | `context_window: int \| None` | `None` | 显式声明上下文窗口大小（推荐留 `None` 交由能力表或宿主兜底） |
| | `max_output_tokens: int \| None` | `None` | 显式最大输出 Token 限制 |
| | `compat: dict[str, Any]` | `{}` | 模型级兼容性覆盖开关 |
| | `cost_per_million_input / output: float` | `0.0` | 输入/输出百万 Token 计费单价 |
| `SlotBinding` | `slot: str`, `kind: ModelKind`, `primary: str` | 必填 | 逻辑槽位与主模型绑定 |
| | `fallbacks: tuple[str, ...]` | `()` | 主模型故障时的降级备选模型 ID 链 |
| | `fail_open: bool` | `False` | 链路全部失败时是否允许 Fail-Open 返回兜底结果 |
| `LlmKitConfig` | `providers`, `models`, `slots` | `{}` | `LlmRouter` 顶层配置容器 |

### 1.2 配置解析函数与 `ConfigSource`

- `resolve_env_placeholders(value: str, *, environ: Mapping[str, str] | None = None) -> str`
- `parse_config_dict(raw: Mapping[str, Any], *, environ: Mapping[str, str] | None = None) -> LlmKitConfig`
- `load_config_file(path: str | Path, *, environ: Mapping[str, str] | None = None) -> LlmKitConfig`
- `StaticConfigSource(config: LlmKitConfig)`
- `FileConfigSource(path: str | Path, *, poll_interval_sec: float = 2.0, environ: Mapping[str, str] | None = None)`
- `CallbackConfigSource(loader: Callable[[], Awaitable[LlmKitConfig]])`

---

## 2. 对话消息、参数与响应模型 (`types.py`)

### 2.1 消息与块模型

- **`LlmBlockType`**：`('text', 'thinking', 'tool_call', 'tool_result', 'image', 'audio', 'file', 'artifact_ref')`
- **`LlmContentBlock`**：`type: LlmBlockType`、`text=''`、`thinking=''`、`signature=None`、`call_id=''`、`name=''`、`arguments={}`、`content=''`、`is_error=False`、`url=None`、`base64=None`、`mime_type='image/png'`、`filename=None`、`audio_format=None`、`task_uid=''`、`task_type=''`、`title=''`、`status=''`
- **`LlmMessage`**：`role: Literal['system','user','assistant','tool']`、`blocks: tuple[LlmContentBlock, ...] = ()`、`metadata: dict = {}`；提供 `LlmMessage.text(role, content, *, metadata=None)` 与 `.plain_text()`。
- **`coerce_llm_message(item: LlmMessage | Mapping[str, Any] | Any) -> LlmMessage`**
- **`normalize_finish_reason(raw: str | None, *, has_tool_calls: bool = False) -> NormalizedFinishReason`**：映射至 `('stop', 'tool_calls', 'length', 'content_filter', 'unknown')`。

### 2.2 `ChatOptions` 全字段

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `enable_thinking` | `bool \| None` | `None` | 是否开启思考过程 |
| `preserve_thinking` | `bool \| None` | `None` | 工具循环中是否保留历史思考轨迹 |
| `reasoning_effort` | `str \| None` | `None` | OpenAI / OpenRouter 推理强度（如 `'low'|'medium'|'high'`） |
| `thinking_budget_tokens` | `int \| None` | `None` | 思考预算 Token 上限 |
| `temperature` | `float \| None` | `None` | 采样温度 |
| `top_p` | `float \| None` | `None` | 核采样 |
| `top_k` | `int \| None` | `None` | Top-K 采样（不支持的提供商按策略裁剪） |
| `presence_penalty` | `float \| None` | `None` | 存在惩罚 |
| `max_tokens` | `int \| None` | `None` | 本次生成最大输出 Token |
| `stop` | `Sequence[str] \| None` | `None` | 停止词列表 |
| `tool_choice` | `str \| dict[str, Any] \| None` | `None` | `'auto' \| 'none' \| 'required'` 或指定函数对象 |
| `response_format` | `dict[str, Any] \| None` | `None` | JSON Schema / `json_object` 输出约束 |
| `clear_thinking` | `bool \| None` | `None` | 智谱 GLM `thinking.clear_thinking` 开关 |
| `unsupported_param_policy` | `'warn' \| 'drop' \| 'raise' \| None` | `None` | 不兼容参数治理策略 |
| `extra_params` | `dict[str, Any]` | `{}` | 透传厂商扩展参数（冲突思考键自动清理） |

### 2.3 响应、用量与多模态决策输出

- **`TokenUsage`**：`prompt_tokens=0`、`completion_tokens=0`、`total_tokens=0`、`cached_tokens=0`、`reasoning_tokens=0`、`@property cache_hit_pct -> float | None`
- **`ChatStreamChunk`**：`kind: 'thinking_delta' | 'content_delta' | 'tool_call_delta' | 'done'`、`delta=''`、`tool_calls=()`、`finish_reason=None`、`usage=None`、`latency_ms=0`、`thinking_signature=None`、`thought_signatures={}`、`@property normalized_finish_reason -> NormalizedFinishReason`
- **`ChatResponse`**：`content: str`、`thinking=''`、`tool_calls=()`、`finish_reason='stop'`、`model=''`、`usage`、`latency_ms=0`、`thinking_signature=None`、`thought_signatures={}`、`api=''`、`diagnostics=()`、`@property normalized_finish_reason -> NormalizedFinishReason`、`to_assistant_message(*, model_name=None, api=None)`
- **`DecisionQuestion`**：`type: 'choice' | 'noul' | 'score'`、`instructions: str`、`criteria: dict[str, str] | list[str] | None = None`
- **`DecisionResult`** / **`DecisionAnswer`** / **`DecisionDiagnostics`**：`ok`、`answers`、`input_tokens`、`latency_ms`、`error_code`、`model`、`native_probability`；`get(name) -> DecisionAnswer | None`。
- **`EmbeddingResult`**：`ok`、`vectors`、`model`、`usage`、`latency_ms`、`error_code`。
- **`RerankResult` / `RerankItem`**：`ok`、`items`（`index`, `score`, `document`）、`model`、`latency_ms`、`error_code`、`fallback_used`。
- **`PingResult`**：`ok`、`model`、`models`、`model_available`、`latency_ms`、`error_code`。

---

## 3. `LlmRouter` 与 `Routed*Client` (`router.py`)

默认槽位常量：`DEFAULT_CHAT_SLOT = 'chat.main'`、`DEFAULT_DECISION_SLOT = 'decision.default'`、`DEFAULT_EMBEDDING_SLOT = 'embedding.default'`、`DEFAULT_RERANK_SLOT = 'rerank.default'`。

| 类 / 方法 | 精确签名 | 说明 |
|---|---|---|
| `LlmRouter.__init__` | `(config: LlmKitConfig, *, wire_registry=None, capability_registry=None, preset_registry=None, transform_registry=None, http_client=None, retry_policy=None, sleep_fn=None)` | 构造路由器实例 |
| `LlmRouter.from_dict` | `classmethod (raw, *, environ=None, ...)` | 从配置字典初始化 |
| `LlmRouter.from_file` | `classmethod (path, *, environ=None, ...)` | 从 YAML/JSON 文件初始化 |
| `LlmRouter.from_source` | `async classmethod (source: ConfigSource, *, watch=False, ...)` | 从可热更新配置源初始化 |
| `list_models` | `(self, *, kind: ModelKind \| None = None) -> list[ModelSpec]` | 列出注册模型 |
| `list_slots` | `(self, *, kind: ModelKind \| None = None) -> dict[str, SlotBinding]` | 列出所有槽位绑定（公开只读） |
| `switch_slot` | `(self, slot: str, primary: str, *, fallbacks=None, fail_open=None) -> SlotBinding` | 运行期永久切换槽位主模型 |
| `override_slot` | `(self, slot: str, model_id: str) -> Iterator[None]` | `with` 协程局部上下文临时覆写槽位 |
| `resolve_capability` | `(self, target: str, *, is_slot: bool \| None = None) -> ResolvedCapability` | 解析四层合并后的模型能力 |
| `resolve_context_window` | `(self, target: str = DEFAULT_CHAT_SLOT, *, is_slot: bool \| None = None, default: int \| None = None) -> int` | 解析有效窗口（显式声明/能力表 > `default` > 32K 保守兜底） |
| `assemble_chat_request` | `(self, target, messages, *, tools=(), options=None, stream=True, is_slot=None) -> AssembledRequest` | 零网络五步请求干跑组装 |
| `explain_model` | `(self, target, *, is_slot=None, options=None, tools=()) -> dict[str, Any]` | 输出全量解析与装配诊断字典 |
| `chat` / `chat_by_model` | `chat(slot='chat.main')` / `chat_by_model(model_id)` | 返回 `RoutedChatClient`（`.stream()` / `.complete(*, disable_retry=False)` / `.ping()`） |
| `decision` | `decision(slot='decision.default') -> RoutedDecisionClient` | `.is_ready` (`@property`) / `.decide(state, questions, *, min_label_mass=None, timeout_sec=None)` / `.ping()` |
| `embedding` | `embedding(slot='embedding.default') -> RoutedEmbeddingClient` | `.embed(texts, *, dimensions=None)` / `.ping()` |
| `rerank` | `rerank(slot='rerank.default') -> RoutedRerankClient` | `.rerank(query, documents, *, top_n=None)` / `.ping()` |
| `ping` / `reload` / `aclose` | 探测模型 `/models`、热替换配置与安全关闭连接池 | — |

---

## 4. 内置预设、能力矩阵与 Wire API (`presets.py`, `capabilities.py`, `adapters/`)

### 4.1 16 个内置 `ProviderPreset`

| `id` | 默认 Wire API | 默认 Base URL | 鉴权 | 核心默认兼容特性 (`default_compat`) |
|---|---|---|---|---|
| `openai` | `openai-completions` | `https://api.openai.com/v1` | `bearer` | `supports_top_k=False` |
| `anthropic` | `anthropic-messages` | `https://api.anthropic.com` | `header` | `anthropic_cache_control`、temp 与 top_p 互斥、思考态禁温度 |
| `google` | `google-genai` | `https://generativelanguage.googleapis.com/v1beta` | `query` | — |
| `openrouter` | `openai-completions` | `https://openrouter.ai/api/v1` | `bearer` | `thinking_control='openrouter'`, `reasoning_extract='both'` |
| `azure` | `openai-completions` | *(自定义)* | `header` | `supports_top_k=False` + `azure_deployment_url` transform |
| `ollama` | `openai-completions` | `http://127.0.0.1:11434/v1` | `none` | `thinking_control='ollama'`, `supports_usage_in_streaming=False` |
| `vllm` | `openai-completions` | `http://127.0.0.1:8000/v1` | `bearer` | `thinking_budget_field='thinking_token_budget'` |
| `sglang` | `openai-completions` | `http://127.0.0.1:30000/v1` | `bearer` | `thinking_budget_field='thinking_budget'` |
| `deepseek` | `openai-completions` | `https://api.deepseek.com/v1` | `bearer` | `deepseek_thinking`, `requires_reasoning_content_in_tool_loop=True`, `flatten_text_content_list=True` |
| `dashscope` | `openai-completions` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `bearer` | `thinking_control='dashscope'`, `thinking_budget_field='thinking_budget'`, `drop_cache_control=False` |
| `zhipu` | `openai-completions` | `https://open.bigmodel.cn/api/paas/v4` | `bearer` | `thinking_control='zai'`, `min_temperature=0.01`, `zai_tool_stream=True` |
| `moonshot` | `openai-completions` | `https://api.moonshot.cn/v1` | `bearer` | `thinking_control='zai'`, `requires_reasoning_content_in_tool_loop=True` |
| `minimax` | `openai-completions` | `https://api.minimaxi.com/v1` | `bearer` | `thinking_control='minimax'`, `min_temperature=0.01` |
| `volcengine` | `openai-completions` | `https://ark.cn-beijing.volces.com/api/v3` | `bearer` | `thinking_control='volcengine'`, `reasoning_extract='reasoning_content'` |
| `siliconflow` | `openai-completions` | `https://api.siliconflow.cn/v1` | `bearer` | `reasoning_extract='reasoning_content'` |
| `generic` | `openai-completions` | *(自定义)* | `bearer` | 通用协议兜底 |

### 4.2 Thinking Toggle 与内置 RequestTransform 微钩子

- **12 种 `ThinkingToggle`**：`'none'`, `'deepseek_thinking'`, `'qwen_chat_template'`, `'dashscope'`, `'zai'`, `'volcengine'`, `'minimax'`, `'openrouter'`, `'ollama'`, `'openai_effort'`, `'anthropic_budget'`, `'gemini_budget'`。
- **3 个内置 `RequestTransform`（`DEFAULT_TRANSFORM_REGISTRY`）**：
  - `azure_deployment_url`：自动组装 Azure OpenAI Deployment URL 与 `api-version`；
  - `glm_disable_thinking_fallback`：GLM 缺陷模型的显式思考关闭兼容；
  - `kimi_named_tool_choice`：Kimi 思考态遇到具名 `tool_choice` 时自动改写防 400。
- **内置模型缺陷识别示例**：`deepseek-reasoner` 标记 `('answer_in_reasoning',)`、`glm-5` 标记 `('thinking_cannot_disable',)`、`kimi-k2-thinking` 标记 `('thinking_always_on',)`。
- **已注册默认 Wire API**：
  - Chat：`openai-completions`（`OpenAiCompletionsAdapter`）、`openai-responses`（`OpenAiResponsesAdapter`）、`anthropic-messages`（`AnthropicMessagesAdapter`）、`google-genai`（`GoogleGenAiAdapter`）；
  - Decision：`systemone`（`SystemOneAdapter`）、`chat-structured-decision`（`ChatStructuredDecisionAdapter`）、`noop`（`NoopDecisionAdapter`）；
  - Embedding：`openai-embeddings`（`OpenAiEmbeddingsAdapter`）；
  - Rerank：`cohere-rerank`（`CohereRerankAdapter`）、`noop`（`NoopRerankAdapter`）。

---

## 5. 装配、切换、决策、重试与探针工具

- **`assembly.py`**：`assemble_chat_request(...) -> AssembledRequest`、`prepare_messages_for_target(...) -> list[LlmMessage]`、`TransformContext`、`RequestTransformRegistry`。
- **`handoff.py`**：
  - `prepare_handoff_messages(messages, *, target_model='', target_api='', source_model=None, supported_modalities=None, unsupported_modality_policy='degrade_to_text', thinking_policy='auto', normalize_tool_call_ids=True) -> list[LlmMessage]`
  - Wire 投影函数：`to_openai_completions_messages`、`to_openai_responses_input`、`to_anthropic_messages`、`to_google_genai_contents`。
- **`judgment.py`**：`Verdict(ok, feedback=None)`、`JudgmentInput(instruction, materials=(), directive='')`、`JudgmentSpec(name, output, max_attempts, failure_policy, max_tokens, ...)`、`JudgmentResult`、`build_judgment_messages`、`pick_forced_tool_call`、`run_judgment(...)`。
- **`retry.py`**：`RetryPolicy(max_attempts=1, base_delay_seconds=1.0, max_delay_seconds=8.0, retry_status_codes={408,429,500,502,503,504}, jitter_ratio=0.25, respect_retry_after=True)`、`is_retryable_error`、`compute_backoff_delay`、`is_truncated`、`run_with_transient_retry`、`complete_with_truncation_retry`。
- **`probe.py`**：`probe_context_window(router, *, slot=None, model_id=None, sizes=(32000, 64000, 128000, 200000), timeout_seconds=180.0, max_tokens=200, transient_attempts=2, seed=None, refine_binary_search=False, max_total_tokens=None) -> WindowProbeReport`、`build_window_probe_messages`。
- **`streaming.py`**：`ThinkTagStreamParser`（`feed` / `flush`）、`split_think_content`、`ToolCallAccumulator`（`feed_delta` / `build`）、`is_malformed_tool_args`（注：`tidaltolabs.agent_llm.streaming` 模块内部另提供 `iter_sse_events`）。
- **异常体系 (`errors.py`)**：`LlmError(error_code, message, *, status_code=500, retryable=False, retry_after=None)`、`ProviderConfigError`、`ModelNotFoundError`、`SlotNotFoundError`、`UnsupportedWireApiError`。
