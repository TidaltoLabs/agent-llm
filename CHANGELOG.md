# CHANGELOG

## [1.5.1] - 2026-12-30

### 变更
- 本仓无功能代码改动，随 `TidaltoLabs/agent-kit` `v1.5.1` 锁步发版（PyPI `1.5.1`）。

## [1.5.0] - 2026-12-30

### 新增与改进
- **B-P1 `ThinkingEncoderRegistry` 与 12 种内置策略**：新增 `thinking_encoders.py`，提供 `@runtime_checkable ThinkingEncoder` 协议与线程安全 `ThinkingEncoderRegistry`（含 12 种内置策略及全局注册/获取便捷函数）；`capabilities.thinking_extra_body` 及 OpenAI/Anthropic/Google 适配器思考参数构造统一委托注册表执行，保持既有行为零回归。
- **`BudgetLedgerStore` / `InMemoryBudgetLedgerStore`**：`evolve_budget.py` 新增 `BudgetLedgerState`、`BudgetLedgerRecordResult`、`BudgetLedgerStore` 窄端口及基于 `threading.Lock` 与 `OrderedDict` LRU 有界去重的 `InMemoryBudgetLedgerStore`；`EvolveBudgetGuard` 新增可选 `ledger_store` 参数，支持线上 Serving 与离线 Evolve 共享账本（docstring 明示 LRU 淘汰后重放旧 `charge_id` 会复扣）。
- **三处轻耦合收口**：
  - `config.py` 的 `parse_config_dict` / `load_config_file` 与 `router.from_dict` / `from_file` 新增可选 `preset_registry` 透传；
  - `router._ping_pair` 下沉协议探活差异至适配器可选 `ping` 钩子（`adapters/base.py` 提供 `default_ping` 与 `BaseChatWireAdapter` 默认实现，Anthropic/Google/Noop 分别承接协议专属头、模型列表解析与零客户端 `MODEL_NOOP`），保留 `ROUTER_CLOSED` Fail-Open；
  - `pool.py` 新增 `AsyncHttpClientLike` 轻量结构协议并放宽 `httpx.AsyncClient` 类型判断，支持自定义异步 HTTP 客户端桩/代理。

### 修复（R14 审计收口）
- **`record_on_exceed` 纳入 `BudgetLedgerStore.try_record` 协议**：移除 `isinstance` 特判；通过签名探测兼容旧 1.x 自定义窄端口实现，守卫层锁存熔断维度并在已熔断时拦截后续对旧账本的写入。
- **守卫实例级 `_latched_dimension` 隔离**：将熔断锁存从账本全局状态改为守卫实例本地状态，避免紧阈值守卫毒化共享同一账本的宽阈值守卫。
- **`' ZAI '` 大小写归一化**：`openai_completions.py` 对 `eff_ctrl` 执行 `.strip().lower()` 归一化，确保大写/空白 `' ZAI '` 同样触发 `tool_stream=True`。
- 依 `TidaltoLabs/agent-kit` 全生态锁步发版纪律升版至 `v1.5.0`（PyPI `1.5.0`）。

## [1.4.1] - 2026-12-30

### 变更
- 全生态锁步对齐 `v1.4.1`（PyPI `1.4.1`）；本仓无功能代码改动，零破坏兼容。

## [1.4.0] - 2026-12-30

### 变更
- 锁步统一升版至 `v1.4.0`（PyPI `1.4.0`）；本仓功能无改动、零破坏兼容，继续保持多模型预配置定位。

## [1.3.2] - 2026-12-30

### 变更
- 全 9 仓锁步升版至 `1.3.2`（无功能代码改动）。

## [1.3.1] - 2026-12-30

### 新增与改进
- **`EvolveBudgetGuard.assert_within_budget()`**：新增线程安全只读预检，已熔断或任一维度达上限（`>=` / `max=0`）时立即抛出 `BudgetExceededError`，不递增任何累计计数也不锁存 `exceeded_dimension`（已锁存时保留原维度）。
- **`EvolveBudgetGuard.record(..., charge_id=...)` 幂等防双计**：新增可选 keyword-only 参数 `charge_id`，持锁按 `strip()` 后标识幂等去重；重复记账忽略累加，已处于熔断态时仍继续抛出 `BudgetExceededError`。
- **`BudgetSnapshot` 四细项 Token 累加**：新增 `prompt_tokens`、`completion_tokens`、`cached_tokens`、`reasoning_tokens` 字段（默认 `0`，向后兼容）；`_extract_usage_deltas` 同步解析并严格校验四类细项，保持 `delta_tokens = max(total_tokens, prompt_tokens + completion_tokens)` 防绕过语义与裸整数输入细项归零。
- 依 `TidaltoLabs/agent-kit` 全生态锁步发版纪律同步升版至 `v1.3.1`（PyPI `1.3.1`）。

## [1.3.0] - 2026-12-29

### 正式版切正说明（GA）
- 汇集 `v1.3.0-rc.1` ~ `v1.3.0-rc.2` 核心演进：新增 `EvolveBudgetGuard`、`BudgetExceededError`、`BudgetSnapshot`（线程安全预算硬熔断与 `max=0` 防护）、匿名判别辅助（`deterministic_shuffle_candidates`、`build_blind_judgment_spec`），并包含 R08 P2-9 修复（`_extract_usage_deltas` 取 `max(total_tokens, prompt_tokens + completion_tokens)` 防止虚低 `total_tokens` 绕过预算熔断）。
- 依 `TidaltoLabs/agent-kit` 全 9 仓 / 13 包严格锁步纪律，正式版切正发布 `v1.3.0` GA（PyPI `1.3.0`），与 `v1.3.0-rc.2` 零功能代码差异。

## [1.3.0-rc.2] - 2026-12-29

### 锁步预发布
- 依 `TidaltoLabs/agent-kit` 全 9 仓 / 13 包严格锁步纪律，预发布对齐 `v1.3.0-rc.2`（PEP 440 `1.3.0rc2`）。
- 本仓无功能代码变更。

## [1.3.0-rc.1] - 2026-12-29

### 新增与修复
- 新增 `EvolveBudgetGuard`、`BudgetExceededError`、`BudgetSnapshot`（线程安全预算硬熔断与 `max=0` 防护）以及 `deterministic_shuffle_candidates`、`build_blind_judgment_spec` 盲评辅助函数。
- **R08 P2-9 修复**：`_extract_usage_deltas` 在 `TokenUsage` 与 `Mapping` 分支均改为 `max(total_tokens, prompt_tokens + completion_tokens)`，防止虚低 `total_tokens` 绕过预算熔断。
- 依 `TidaltoLabs/agent-kit` 全 9 仓 / 13 包严格锁步纪律，预发布对齐 `v1.3.0-rc.1`（PEP 440 `1.3.0rc1`）。

## [1.2.0] - 2026-12-21

### 正式版切正说明（GA）
- 经两大生产业务宿主（`huanxi-menagement` 与 `big-data-project`）基于 `v1.2.0-rc.3` 联合复验并签字 **`Go for v1.2.0 GA`**，且通过 `agent-kit` `R07` 终局深度自审与三轮双路红队复审（**`PASS · 0 P0 / 0 P1`**），与 `v1.2.0-rc.3` **零业务逻辑差异**锁步切正发布正式版 `1.2.0`。
- 汇总 `v1.2.0-rc.1 ~ rc.3` 核心演进：新增 `LlmCallInterceptor`（含 `CURRENT_CALL_ID` 防跨 `yield` 泄漏）、`KeyedRouterPool`（LRU + 租约安全回收 + `evicted_total` + 活跃命中回收过期路由器修复）、`HandoffPolicy.for_locale` 贯通全部内置 Chat 适配器、`OpenAiEmbeddingsAdapter` 内联错误检测、发布脚本精确边界与 `__version__` 断言。

## [1.2.0-rc.3] - 2026-12-21

### 问题修复与发布加固
- **修复 `KeyedRouterPool.get_or_create` 命中活跃键泄漏过期路由器（P1）**：`keyed_pool.py` 在首次持锁命中 `existing is not None` 时立即将已摘除的 `evicted_routers` 存入 `_pending_close`，确保后续 `aclose()` / `aclose_current_loop()` 完整回收。
- **`KeyedRouterPool` 边角加固**：`aclose_current_loop()` 改为遍历活跃路由器后再摘取 `_pending_close`（防中途取消丢待关闭条目）；`aclose()` 改为先完成 `_close_routers(to_close)` 再快照并等待 `_bg_close_tasks`；移除死方法 `_track_bg_task`；修正 `retired_count` 文档注释明确“在途租约全部退出后归 `0`”。
- **`OpenAiEmbeddingsAdapter` 内联错误检测**：解析 HTTP 200 JSON 响应后补充调用 `raise_for_inline_error`，与对话适配器行为保持一致。
- **发布脚本加固**：`.github/scripts/release_check.py` 收紧 CHANGELOG 节标题正则为精确版本边界，并校验 `src/tidaltolabs/agent_llm/__init__.py` 中 `__version__` 与 Tag 映射 PEP 440 版本一致。
- 依 `TidaltoLabs/agent-kit` 全生态锁步发版纪律升版至 `1.2.0rc3`（`v1.2.0-rc.3`）。

## [1.2.0-rc.2] - 2026-12-21

### 新增与改进
- **`KeyedRouterPool` 可观测性语义增强**：
  - 明确 `retired_count` 文档注释为“已移出活跃表、仍有在途租约等待安全关闭的退役条目数（`aclose()` 完成后归 `0`）”；
  - 新增只读属性 `evicted_total -> int`，在 `_collect_expired_locked` 与 `_evict_overflow_locked` 每次将条目移出 `_entries` 时累计递增，且绝不随 `aclose()` 归零。
- 依 `TidaltoLabs/agent-kit` 全生态锁步发版纪律升版至 `1.2.0rc2`（`v1.2.0-rc.2`）。

## [1.2.0-rc.1] - 2026-12-20

### 新增特性
- **统一调用拦截器契约（`interceptors.py`）**：新增并顶层导出 `LlmCallContext`、`LlmCallOutcome`、`LlmCallInterceptor`（Protocol，支持同步/异步与部分钩子实现）。`RouterOptions` 新增 `interceptors`、`interceptor_error_policy`（`"log"` / `"raise"`，默认 `"log"` 隔离异常）与 `handoff_policy`，`LlmRouter` 暴露只读 `interceptors` 属性。在 `routed_clients.py` 单次实际发包 attempt 层切入四类客户端（`Chat.stream` / `Chat.complete` / `Decision.decide` / `Embedding.embed` / `Rerank.rerank`），**零拦截器走零开销快路径**；流式提前 `break`/`aclose()` 触发 `aborted=True`（绝不在 `GeneratorExit` 中 `yield`）；`asyncio.CancelledError` 触发 `on_error(cancelled=True)` 后原样抛出；通过 `contextvars.ContextVar` 在嵌套桥接调用（如 `ChatStructuredDecisionAdapter` 内部二次调 `router.chat_by_model`）中注入 `parent_call_id`；`after`/`error` 按洋葱逆序调用。
- **键控路由器 LRU 连接池（`keyed_pool.py`）**：新增并顶层导出脱敏指纹函数 `config_fingerprint(config, *, options_key="")`（SHA-256，不泄露明文 `api_key`）与线程安全有界 LRU 池 `KeyedRouterPool(max_size=64, idle_ttl_sec=None)`；提供租约 API `async with pool.acquire(key, builder) as router:`（淘汰优先选 `lease_count == 0` 条目，全在途时标记 `evicted=True` 移出活跃表并由最后一个归还者安全 `aclose()`，绝不撞断在途流或多步 ReAct）、同步便捷方法 `get_or_create(key, builder)`、`aclose_current_loop()` 与 `aclose()`（支持异步上下文管理器）。
- **`HandoffPolicy.for_locale` 与 `JudgmentSpec` 可定制提示**：`HandoffPolicy` 新增类方法 `for_locale("en" | "zh")`（非法 `locale` 显式抛 `ValueError`）；`JudgmentSpec` 与 `build_judgment_messages` 新增可选 `default_directive` 与 `malformed_args_feedback`（默认保持英文中性文案零破坏）。

### 问题修复（R05 盲审全部 P1/P2）
- **`HandoffPolicy` 全链路贯通**：将 `RouterOptions.handoff_policy` 贯通至 `BaseChatWireAdapter._assemble_request`、`WireApiRegistry.with_synced_registries`、`assembly.py`、`LlmRouter.assemble_chat_request` / `explain_model` 及全部 4 个内置 Chat 适配器。
- **`probe.py` 严格校验 `locale`**：新增 `_normalize_locale`，仅接受 `"en"` 或 `"zh"`，传入非法值（如 `"zh-CN"` / `"ja"` / `""`）显式抛出 `ValueError`。
- **`chat_decision.py` 双 P1 修复**：`prompt_template` 改为单趟正则仅安全替换 `{state}` 与 `{questions}` 字面量（模板含 JSON 示例 `{}` 不再触发 `KeyError`，亦防值内二次替换）；捕获 `LlmError` 时放行 `exc.error_code == "ROUTER_CLOSED"` 原样抛出不吞噬。
- **`handoff.py` 3 处静默丢块修复**：
  - `to_openai_completions_messages`：启用 `flatten_text_content_list=True` 且消息含多模态块时保留 `content_parts`，不再丢弃图片/音频/文件块；
  - `to_openai_responses_input`：处理 `audio` 块、非 `user` 角色媒体块及无 `tool_result` 的 `role="tool"` 消息（按 `HandoffPolicy` 降级文本占位，不静默丢弃）；
  - `to_anthropic_messages`：空 `user` 消息同样以 `empty_message_placeholder` 兜底，并将 `audio` 块按策略降级为文本占位。
- **`RoutedEmbeddingClient.embed` 参数对称**：补齐 `disable_retry: bool = False`，与其他 3 类路由客户端保持一致。

### 测试与依赖
- `[project.optional-dependencies].dev` 新增 `hypothesis>=6.100`（核心运行时依赖仍仅保留 `httpx>=0.27,<1.0` 与 `PyYAML>=6.0`），新增 `tests/test_property_fuzz.py` 属性测试及拦截器、`KeyedRouterPool`、R05 修复专项单测。
- 依 `TidaltoLabs/agent-kit` 锁步发版纪律升版至 `1.2.0rc1`（`v1.2.0-rc.1`）。

## [1.1.0] - 2026-12-20

### 正式版发布（GA）
- 经两大真实业务宿主（`huanxi-menagement` 与 `big-data-project`）基于 `v1.1.0-rc.3` 联合验收并签字确认 **`Go for v1.1.0 GA`**，正式由 `1.1.0rc3` 切正发布稳定版 `1.1.0`（PyPI `1.1.0`）。
- 完整能力与破坏性变更汇总见下方 `1.1.0-rc.1`、`1.1.0-rc.2` 与 `1.1.0-rc.3` 条目；本切正提交零业务逻辑改动。

## [1.1.0-rc.3] - 2026-12-20

### 新增与优化
- **窗口探针支持双语提示词（`locale`）**：`build_window_probe_messages` 与 `probe_context_window` 新增 keyword-only 参数 `locale: Literal["en", "zh"] = "en"`。默认 `"en"` 保持现有英文中性提示词不变；传入 `"zh"` 时返回语义对称的中文双口令提示词（原样嵌入 `secret_head` 与 `[MIDDLE_TOKEN: {secret_mid}]`，并要求仅回复英文逗号分隔的两个口令），`probe_context_window` 正确透传该参数。
- 依 `TidaltoLabs/agent-kit` 全生态锁步发版纪律同步升版至 `1.1.0rc3`（`v1.1.0-rc.3`）。

## [1.1.0-rc.2] - 2026-12-20

### 破坏性变更
- **`LlmRouter` 构造器彻底收敛为双参签名**：`LlmRouter.__init__` 精简为 `(config: LlmKitConfig, *, options: RouterOptions | None = None)`，移除 9 个残留扁平兼容关键字参数及 `_resolve_router_options` 胶水；同步移除 `from_dict`、`from_file`、`from_source` 上的透传 `**kwargs`。全部可选注册表、连接池与重试配置统一经 `RouterOptions` 传入。

### 新增与优化
- **`ModelCapabilityRegistry` 显式开关 `strip_version_suffix`**：新增 keyword-only 参数 `strip_version_suffix: bool = True`（并在 `with_overrides`、`with_override_file`、`from_file` 正确接受/透传）。设为 `False` 时，`resolve()` 与 `has_window_row()` 跳过日期/快照后缀剥离，避免 `exact_base` 误命中其他版本精确行。
- **`adapters/__init__.py` 再导出 `SystemOneAdapter` 与 `register_systemone_adapter`**：支持直接 `from tidaltolabs.agent_llm.adapters import SystemOneAdapter, register_systemone_adapter`；`WireApiRegistry` 默认仍不注册 `"systemone"`，顶层 `tidaltolabs.agent_llm` 亦不导出，保持核心路由零额外耦合。

## [1.1.0-rc.1] - 2026-12-19

### 破坏性变更
- **`SystemOneAdapter` 降格为显式可插拔适配器**：从顶层 `__init__.py`、`adapters/__init__.py` 及 `WireApiRegistry` 默认决策协议注册表中移除 `SystemOneAdapter` / `"systemone"`，避免核心路由层隐式强绑定私有决策端点。需继续使用的宿主请改用 `from tidaltolabs.agent_llm.adapters.systemone import SystemOneAdapter, register_systemone_adapter` 并显式注册（`register_systemone_adapter(router, max_concurrency=8)`）。
- **内置提示词与 Handoff 降级文案改为语言中性英文默认**：`handoff.py` 新增 `HandoffPolicy` / `DEFAULT_HANDOFF_POLICY`（英文默认占位与降级模板），`judgment.py`、`probe.py` 与 `adapters/chat_decision.py`（新增可选 `prompt_template`）移除硬编码中文默认提示词；需要中文文案的宿主可通过注入 `HandoffPolicy`、`prompt_template` 或显式传参自定义。
- **OpenAI Responses 装配默认行为变更**：`reasoning_effort` 非 `"none"` 或 `enable_thinking=True` 时自动附带 `"summary": "auto"`；移除 `extra_params.generationConfig` 误合并逻辑，改为浅合并 `extra_params.text`。
- **内联错误默认重试语义收紧**：`raise_for_inline_error` 不再对未知/非结构化错误默认置 `retryable=True`，新增 `insufficient_quota`、`billing_hard_limit_reached`、`authentication_error`、`permission_error`、`invalid_api_key`、`model_not_found`、`not_found_error`、`request_too_large`、`failed_precondition`、`bad_request` 为不可重试。
- **`LlmRouter.aclose()` 后禁止继续复用**：`aclose()` 会置 `_closed=True`，后续调用 `_borrow_http_client` 抛出 `LlmError("ROUTER_CLOSED")`（客户端异步创建期间关闭会立即回收并抛出）；多事件循环轮次复用请改用 `aclose_current_loop()`。

### 新增与修复
- **外置 JSON 数据目录与后缀窗口匹配**：将 16 条网关预设与 63 条模型能力迁出至 `src/tidaltolabs/agent_llm/data/{presets,capabilities}.json`（经 `importlib.resources` 加载并在 `pyproject.toml` 声明 Hatch `artifacts`），新增严格校验加载器（`load_presets_from_json`/`load_presets_file`/`load_capabilities_from_json`/`load_capabilities_file`）及外部覆写方法（`with_overrides`/`with_override_file`/`from_file`）；新增 `strip_model_version_suffix()` 与 `exact_raw > exact_base > prefix` 回退匹配；`thinking_extra_body` 支持透传 `provider_preset` 与 `preset_compat`。
- **有界并发与重试体系加固**：`SystemOneAdapter` 新增 `max_concurrency` 并按调用现场创建 `asyncio.Semaphore`；`_parse_retry_after` 支持 RFC 7231 HTTP-date；`RetryPolicy` 新增 `max_retry_after_seconds` 与 `LLM_STREAM_INVALID_JSON` 传输码；`RoutedDecisionClient` / `RoutedRerankClient` 接入 `retry_policy` 与 `disable_retry`。
- **多协议流式与消息保真修复**：
  - `OpenAiCompletionsAdapter` 与 `streaming.py`：保留无结构化推理增量时的 `<think>` 兜底、补齐流式 `reasoning_fallback_into_content`、支持 `list` 形态 `msg.content`、`ToolCallAccumulator` 兼容重复完整函数名、`ThinkTagStreamParser` 支持正文后与多块 `<think>`、`iter_sse_events` 新增 `strict_json=True`（四大 Chat 适配器流式统一启用）；
  - `OpenAiResponsesAdapter`：监听并 flush `output_item.added`/`function_call_arguments.{delta,done}`/`output_item.done`，`complete()` 接入 `raise_for_inline_error` 与 `status=="failed"` 检查；
  - `AnthropicMessagesAdapter` & `types.py`：新增 `redacted_thinking` 块与 `thinking_blocks` 字段，流式/非流式逐块保留多 `thinking` 独立 `signature`，空过滤后 assistant 回填 `empty_message_placeholder`，修复 `thinking_budget_tokens=0` 与超 `max_output_tokens` 钳制诊断；
  - `GoogleGenAiAdapter` & `handoff.py`：处理 `promptFeedback.blockReason` 映射至 `content_filter`，`normalize_finish_reason` 补充 `"image_safety"`/`"jailbreak"`/`"prompt_blocked"`，反查 `tool_result.name` 并透传 `id`，保留响应 `functionCall.id`。
- **并发与工程健壮性**：`LlmRouter._borrow_http_client` 同一锁临界区内递增 `_inflight_counts` 消除 TOCTOU，`switch_slot` 加锁与快照解析，`_schedule_loop_close` 锁保护并跟踪跨 loop `Future`，`aclose()` 不强关在途 `_retired_clients` 且安全排空后台任务；`FileConfigSource` 改为 `asyncio.to_thread` 并记录热重载告警日志；`judgment.py` 扩展 `chat_options_overrides` 白名单、校验代码 Bug 零重试并单工具自动绑定 `tool_choice`。
- **M34b 模块拆分、可插拔装配与怪癖加固**：
  - 将 `router.py`（1,521 → 648 LOC）拆解为 `pool.py`（`HttpClientPool` 连接池与跨 loop 回收）、`routed_clients.py`（合并公共链路重试与 Failover 的四类 `Routed*Client`）及 `RouterOptions` 构造聚合对象；删除 0 调用死函数 `_should_use_slot`，抽出统一 `_lookup_model_pair` 与 `_resolve_is_slot`，保持原有公开与测试兼容属性；
  - 将 `assembly.py`（1,127 → 472 LOC）内硬编码的 4 家协议请求体与默认端点下沉回各自 Chat Adapter，新增 `BaseChatWireAdapter` 与 `RegistryBundle` 收敛三注册表透传样板，`assemble_chat_request` 与 `explain_model` 恢复真正可插拔的 `WireApiRegistry` 动态分派；抽出 `adapters/base.py:parse_tool_arguments` 消除三处重复工具参数解析；
  - 将 `capabilities.py`（711 → 529 LOC）的 JSON Schema 校验加载逻辑拆出至 `capabilities_loader.py` 并显式重导出；将 `assembly.py` 与 `handoff.py` 的双遍 thinking 清洗合并为单趟 `_normalize_messages_single_pass`，并将 `handoff.py` 21 行手写块克隆改为 `dataclasses.replace`；
  - 对大规格 Spec / Options 数据类（`ProviderConfig`、`ModelSpec`、`ChatOptions`、`JudgmentSpec`、`ModelCapability`、`ResolvedCapability`、`ProviderPreset`、`TransformContext`、`AssembledRequest`、`RouterOptions`）启用 `kw_only=True`，并对可变 `dict`/`Sequence` 字段补齐 `__post_init__` 防污染拷贝；
  - 补充空 `choices: []`、重复 `tool_call_id` / 复用 `index`、流中途断连（`RemoteProtocolError`）、多协议 HTTP 200 内联错误 VCR 夹具与可插拔 `WireApiRegistry` 回归用例。
- **M37-Fix（R04 盲审修复）**：
  - `ChatStreamChunk` 新增可选 `model: str | None = None`、`api: str | None = None` 字段，贯通四大 Chat 适配器（`OpenAiCompletionsAdapter`、`OpenAiResponsesAdapter`、`AnthropicMessagesAdapter`、`GoogleGenAiAdapter`）流式 `done` chunk 透传响应实际返回的 `model`（缺失回退请求 `model.model_name`）与对应 `api`，修复多模型路由/fallback 切换时流式来源失真；
  - 在 `presets.py` 抽取统一常量 `DEFAULT_AZURE_API_VERSION = "2024-10-21"` 与 `resolve_azure_api_version(provider, preset)`，消除 `assembly.py` 与 `router.py` 中的 Azure `api-version` 重复回退逻辑；补充对应单测覆盖。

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
