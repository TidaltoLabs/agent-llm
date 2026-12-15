# agent-llm 使用指南

本指南说明如何配置与使用 `tidaltolabs-agent-llm`，涵盖配置加载、四层能力解析、思维链与多协议适配、跨模型切换、结构化评估与上下文探针。

---

## 1. 配置结构与双模热更新

### 1.1 规范 YAML / 字典配置（1.0 冻结基准）

- `providers` 与 `models` 推荐使用键值映射 `{id: {...}}`（亦兼容列表 `[{id: ...}]`）；
- 凭据统一置于 `auth.token`（顶层 `api_key` 为便捷简写）；
- 环境变量占位符支持 `${env:VAR}`（缺失抛 `ProviderConfigError`）与 `${env:VAR:-default}`。

```yaml
providers:
  dashscope_prod:
    preset: dashscope                # 自动填充 base_url、auth 与 thinking 兼容配置
    auth:
      type: bearer
      token: "${env:DASHSCOPE_API_KEY}"
    timeout_ms: 90000

  azure_east:
    preset: azure
    base_url: "https://my-org.openai.azure.com"
    auth:
      type: header
      header_name: "api-key"
      token: "${env:AZURE_OPENAI_KEY}"
    extra_options:
      api_version: "2024-10-21"

models:
  qwen_main:
    provider: dashscope_prod
    model_name: qwen3-32b
    kind: chat
    api: openai-completions
    context_window: 128000           # 若置空，由 resolve_context_window 按能力表或宿主兜底值解析

slots:
  chat.main:
    kind: chat
    primary: qwen_main
    fallbacks: []
    fail_open: false
```

### 1.2 三种 `ConfigSource` 与热重载

- `StaticConfigSource(config)`：内存静态配置，无监听变化。
- `FileConfigSource(path, poll_interval_sec=2.0, environ=None)`：按轮询间隔监听配置文件变更并自动调用 `router.reload(new_config)`。
- `CallbackConfigSource(loader)`：适配数据库/配置中心异步拉取。

```python
from tidaltolabs.agent_llm import FileConfigSource, LlmRouter

router = await LlmRouter.from_source(FileConfigSource("llm.yaml"), watch=True)
# 使用完毕释放连接池与监听任务
await router.aclose()
```

---

## 2. 四层能力解析与诊断（Dry-Run `explain_model`）

`LlmRouter` 每次装配请求前，按由低到高优先级四层叠加得出 `ResolvedCapability`：
1. **L1 通配与通用模型规律（`ModelCapabilityRegistry`）**：按优先级顺序依次命中 `wildcard (*)` -> `prefix` -> `preset+prefix` -> `exact`。
2. **L2 厂商预设默认兼容项（`ProviderPreset.default_compat`）**：通过 `provider.preset` 显式声明或根据 `base_url` 的 `url_patterns` 自动推断（如识别 `api.deepseek.com` -> `deepseek`）。
3. **L3 模型级覆盖项（`ModelSpec.compat` / `context_window` / `max_output_tokens`）**。
4. **L4 单次请求选项（`ChatOptions` + `unsupported_param_policy` + 选中 `RequestTransform` 微钩子）**。

排查某模型最终到底发出了什么请求参数、为何某个字段被裁剪或降级，直接零网络调用 `router.explain_model(...)`：

```python
diag = router.explain_model(
    "chat.main",
    options=ChatOptions(enable_thinking=True, temperature=0.3),
)
print(diag["url"], diag["matched_rules"], diag["diagnostics"], diag["request_body"])
```

---

## 3. 统一对话接口与思维链（Thinking）控制

### 3.1 统一 `ChatOptions` 与 `unsupported_param_policy`

消费方不关心目标模型属于哪家厂商，只传入统一 `ChatOptions`：
- `enable_thinking: bool | None`：统一开启/关闭扩展思考；底层按 12 种 `ThinkingToggle` 自动注入不同请求字段（见 [API 参考](api-reference.md)）。
- `preserve_thinking: bool | None`：是否在工具调用多轮循环中保留模型先前的 `thinking` / `reasoning_content`（DeepSeek Reasoner、GLM、Kimi 在开启工具循环时要求必须回传前序推理内容，否则报 400）。
- `unsupported_param_policy: Literal["warn", "drop", "raise"] | None`：当某厂商不支持特定参数时（如 Anthropic 思考态不支持 `top_k` 或同时传 `temperature` 与 `top_p`），可选择记录诊断并静默丢弃（`"drop"`）、打日志警告（`"warn"`）或严格抛异常（`"raise"`）。

### 3.2 流式与非流式统一输出

- **流式与非流式**：`router.chat("chat.main").stream(...)` 产出归一化 `ChatStreamChunk`（`kind`: `"thinking_delta" | "content_delta" | "tool_call_delta" | "done"`），`router.chat("chat.main").complete(...)` 返回归一化 `ChatResponse`，二者均自带 `@property normalized_finish_reason`（`'stop' | 'tool_calls' | 'length' | 'content_filter' | 'unknown'`）。`ChatResponse` 还提供 `to_assistant_message()`。

---

## 4. 跨模型切换保护（Context Handoff）与槽位临时覆盖

当一个 Agent 回合中途需要切换模型（例如主循环用强推理模型，最后润色或局部判断切到另一模型/API）时，直接透传原历史极易触发第三方 400：

```python
from tidaltolabs.agent_llm import prepare_handoff_messages

safe_history = prepare_handoff_messages(
    history,
    source_model="claude-sonnet-4-5",
    target_model="deepseek-chat",
    target_api="openai-completions",
    unsupported_modality_policy="degrade_to_text",  # image/audio/file 不支持时安全降级为文本提示
    thinking_policy="auto",                         # 跨模型自动剥离异构 thinking / 缺失 signature
    normalize_tool_call_ids=True,                   # 超长或含特殊符号的 call_id 映射为 16 位紧凑合法串
)
```

如果需要在单次异步任务上下文（`asyncio.Task`）中临时把某个槽位（如 `"chat.main"`）重路由到指定模型，而不影响全局并发请求，使用上下文管理器：

```python
with router.override_slot("chat.main", "other_model_id"):
    win = router.resolve_context_window("chat.main")
    resp = await router.chat("chat.main").complete(msgs)
```

---

## 5. System One 结构化决策与强约束 Judgment 原语

### 5.1 System One（`router.decision(slot)`）

针对意图护栏（Intent Guard）、领域准入、快慢通道分类等需要极低延迟、可校验概率置信度（且不可乱编枚举）的场景，`SystemOneAdapter` 通过 `/v1/systemone` 一次批处理最多 64 题并支持大题组自动并发切片：

```python
from tidaltolabs.agent_llm import DecisionQuestion

res = await router.decision("decision.default").decide(
    state="用户询问：查看上周各分公司销售额并导出 Excel",
    questions={
        "need_export": DecisionQuestion(
            type="choice",
            instructions="用户是否明确要求导出文件？",
            criteria={"yes": "明确提出导出/下载文件", "no": "仅查询或讨论"},
        ),
        "confidence_score": DecisionQuestion(
            type="score",
            instructions="评估诉求与数仓分析域的相关性（1~5）",
            criteria=["1", "2", "3", "4", "5"],
        ),
    },
    min_label_mass=0.6,
)
if res.ok:
    ans = res.get("need_export")
    print(ans.choice, ans.confidence, ans.uncertain)
```

### 5.2 强约束 `run_judgment`

当没有专用 Decision 端点、希望通过常规 Chat 模型 + 强制工具调用或结构化文本执行严格评审（支持校验反馈重试、`fallback` 兜底及温度锁定 `0.0`）时，使用 `run_judgment(spec, make_input, router=router, slot=...)`。

---

## 6. 重试策略与上下文窗口探针

- **瞬态重试与截断续采**：`RetryPolicy` 默认仅针对 `408 / 429 / 500 / 502 / 503 / 504` 进行指数退避（带抖动与 `Retry-After` 尊重）；`complete_with_truncation_retry` 在发生 `length`/`max_tokens`/`max_output_tokens` 截断时自动倍增 `max_tokens`（最高至 `max_tokens_cap=32768`）重试一次。
- **真实有效窗口探针**：调用 `await probe_context_window(router, slot="chat.main", sizes=(32000, 64000, 128000, 200000))` 执行“首部+中部秘密口令召回测试”，验证推理后端（尤其是私有 vLLM/SGLang）实际可召回无衰减的上下文窗口大小。
