# tidaltolabs-agent-llm

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

`TidaltoLabs/agent-kit` 的 **L0 统一多模型路由、四层能力解析与结构化决策底座**（PEP 420 原生命名空间包 `tidaltolabs.agent_llm`，当前基准版本 `1.0.0b8`）。

将业界 OpenAI（Chat Completions 与 Responses API 双 Wire）、Anthropic Messages、Google Gemini GenerateContent 四大主流对话协议、国内模型思考态与兼容怪癖（DeepSeek / Qwen / GLM / Kimi / MiniMax / 豆包 / vLLM / SGLang / Ollama）、以及结构化概率决策网关（System One `/v1/systemone`）、Embedding、Rerank 统一收口为一套标准化输入/输出与透明故障切换架构。

## 核心架构

```mermaid
flowchart TB
    Caller["消费方 (agent-core / 业务应用)"] --> Router["LlmRouter (槽位路由 / 热配置 / 熔断降级链)"]
    Router --> Pipeline["五步统一装配管线 assemble_chat_request"]
    Pipeline --> Preset["ProviderPreset (16 种内置厂商预设 / URL 模式自动识别)"]
    Pipeline --> Cap["ModelCapabilityRegistry (exact > preset+prefix > prefix > wildcard)"]
    Pipeline --> Trans["RequestTransformRegistry (azure / glm / kimi 微钩子)"]
    Pipeline --> Handoff["handoff 跨模型清洗与消息投影"]
    Handoff --> Adapters["WireApiAdapter 适配器层"]
    Adapters --> Chat["Chat: openai-completions / openai-responses / anthropic-messages / google-genai"]
    Adapters --> Dec["Decision: systemone / chat-structured-decision / noop"]
    Adapters --> ER["Embedding: openai-embeddings | Rerank: cohere-rerank / noop"]
```

## 安装

当前总仓统一预发布基准为 **`1.0.0b8`**（要求 Python `>=3.11`）：

```bash
# uv（推荐）
uv add --prerelease=allow "tidaltolabs-agent-llm==1.0.0b8"

# pip
pip install "tidaltolabs-agent-llm==1.0.0b8"
```

运行时依赖：`httpx>=0.27`、`pyyaml>=6.0`。

## 快速上手

```python
import asyncio
from tidaltolabs.agent_llm import (
    ChatOptions,
    LlmMessage,
    LlmRouter,
    ProviderConfig,
)

# 1. 零代码手写 URL/兼容键，直接从字典或 YAML 文件构建路由器
config_dict = {
    "providers": {
        "deepseek_main": {
            "preset": "deepseek",
            "api_key": "${env:DEEPSEEK_API_KEY:-sk-demo}",
        }
    },
    "models": {
        "ds_chat": {
            "provider": "deepseek_main",
            "model_name": "deepseek-reasoner",
            "kind": "chat",
            "api": "openai-completions",
        }
    },
    "slots": {
        "chat.main": {
            "kind": "chat",
            "primary": "ds_chat",
            "fallbacks": [],
            "fail_open": False,
        }
    },
}

async def main() -> None:
    router = LlmRouter.from_dict(config_dict)
    # 2. 干跑诊断解析后的能力画像、URL 与请求体（零网络调用）
    report = router.explain_model("chat.main", options=ChatOptions(enable_thinking=True))
    print("解析上下文窗口:", router.resolve_context_window("chat.main"), "规则:", report["matched_rules"])

    # 3. 通过标准流式接口调用对话
    async for chunk in router.chat("chat.main").stream(
        [LlmMessage.text("user", "用一句话解释水平触发状态机。")],
        options=ChatOptions(enable_thinking=True, temperature=0.2),
    ):
        if chunk.kind == "content_delta":
            print(chunk.delta, end="", flush=True)
    await router.aclose()

# asyncio.run(main())
```

## 核心特性速览

- **四大对话协议统一抽象**：消费方只面向 `LlmMessage`、`ChatOptions`、`ChatStreamChunk`、`ChatResponse`，底层自动完成 OpenAI Completions / OpenAI Responses / Anthropic Messages / Google GenAI 的消息投影与流式事件归一。
- **16 种厂商 Preset + 63 条内置模型能力画像**：自动识别 `openai`、`anthropic`、`google`、`openrouter`、`azure`、`ollama`、`vllm`、`sglang`、`deepseek`、`dashscope`、`zhipu`、`moonshot`、`minimax`、`volcengine`、`siliconflow`、`generic`（精确到 `thinking_toggle`、`reasoning_field`、`known_defects`、温度区间与工具流缺陷规避）。
- **12 种思维链控制统一**：屏蔽底层 `reasoning_effort`、`chat_template_kwargs`、`enable_thinking`、`thinking.budget_tokens`、`thinkingConfig` 等差异，并在工具循环自动保留 `reasoning_content` / 签名防止 400。
- **跨模型上下文 Handoff**：支持从模型 A（例如带 `thinking` 签名或图像）无缝切换至模型 B 时自动剥离/降级不兼容内容块并规整 `tool_call_id`。
- **结构化门禁与工程韧性**：内置 System One `/v1/systemone`（`choice`/`noul`/`score`）、强约束 `run_judgment` 判定原语、指数退避重试与截断扩 `max_tokens` 自动重采、真实上下文有效窗口实测 `probe_context_window`。

## 文档导航

| 文档 | 内容摘要 | 适用读者 |
|---|---|---|
| [使用指南](docs/guide.md) | 热配置源、四层能力覆盖顺序、统一 Thinking 开关、Handoff 切换、System One 与窗口探针实践 | 应用开发者 / 模型运维配置 |
| [完整 API 与参数参考](docs/api-reference.md) | 全部模块类/方法签名、默认值、16 个 Preset 参数表、63 条默认模型画像、`ChatOptions` 全字段与 Wire API | 深度定制与集成研发 |
| [跨仓对接契约](docs/integration.md) | 与 `agent-core`、`agent-runtime`、`agent-plugins` 及私有推理网关（vLLM/SGLang/SystemOne）的对接方式 | 全栈接入与内核维护 |

## 本地验证

```bash
uv run --extra dev ruff check .
uv run --extra dev mypy src tests
uv run --extra dev pytest --cov=tidaltolabs.agent_llm --cov-fail-under=85 -q
```

## 开源协议

[Apache-2.0](LICENSE)
