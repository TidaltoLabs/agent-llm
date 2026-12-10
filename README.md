# tidaltolabs-agent-llm

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

`TidaltoLabs/agent-kit` 的 L0 多协议模型统一对接与决策路由层（Python `>=3.10`）。借鉴 `pi-ai` 的简洁设计，通过 **Wire API × ProviderConfig × ModelSpec + SlotBinding** 三层解耦抽象，统一纳管 `chat`、`decision`（System 1）、`embedding` 与 `rerank` 四类模型能力，同时支持本地桌面单机配置与服务端动态热重载。

## 安装

```bash
pip install tidaltolabs-agent-llm
# 或使用 uv
uv add tidaltolabs-agent-llm
```

## 支持的协议矩阵

| 类别 (`kind`) | Wire API (`api`) | 说明 |
| --- | --- | --- |
| `chat` | `openai-completions` | OpenAI / vLLM / DeepSeek / Qwen / 兼容端点（支持 `<think>` / `reasoning_content` 提取与流式工具增量聚合） |
| `chat` | `openai-responses` | OpenAI Responses API |
| `chat` | `anthropic-messages` | Anthropic Claude Messages API（支持 thinking 块透传与前缀缓存策略声明） |
| `chat` | `google-genai` | Google Gemini `generateContent` / `streamGenerateContent` |
| `decision` | `systemone` | 通用 System One (`/v1/systemone`) 概率决策协议（兼容 Jev、Decision 系列及任意第三方实现；支持 `choice` / `noul` / `score`） |
| `decision` | `chat-structured-decision` | 复用任意已注册 `chat` 模型通过 JSON 结构化出题模拟 System 1 判定 |
| `decision` | `noop` | 无决策模型时的空降级占位 |
| `embedding` | `openai-embeddings` | 通用 `/embeddings` 批量向量化 |
| `rerank` | `cohere-rerank` | 通用 `/v1/rerank` 精排（兼容 Cohere / BGE-Reranker / Jina / vLLM / SiliconFlow） |
| `rerank` | `noop` | Fail-Open 原序返回占位 |

## 配置文件示例（支持列表与字典写法及 `${env:VAR}` 热替换）

```yaml
providers:
  openai:
    base_url: "https://api.openai.com/v1"
    auth:
      type: bearer
      token: "${env:OPENAI_API_KEY}"
  systemone_srv:
    base_url: "http://decision-srv.internal/v1"
    timeout_ms: 3000

models:
  openai/gpt-4o:
    provider: openai
    model_name: gpt-4o
    kind: chat
    api: openai-completions
  systemone_srv/router:
    provider: systemone_srv
    model_name: systemone
    kind: decision
    api: systemone

slots:
  chat.main:
    kind: chat
    primary: openai/gpt-4o
  decision.router:
    kind: decision
    primary: systemone_srv/router
    fail_open: true
```

## 快速上手

```python
from tidaltolabs.agent_llm import DecisionQuestion, LlmMessage, LlmRouter

router = LlmRouter.from_file("llm.yaml")

# 1. 对话槽位流式输出
async for chunk in router.chat("chat.main").stream([LlmMessage.text("user", "分析系统健康度")]):
    if chunk.kind == "content_delta":
        print(chunk.delta, end="")

# 2. System 1 概率决策（全链路 Fail-Open）
res = await router.decision("decision.router").decide(
    {"query": "查看订单趋势"},
    {"need_sql": DecisionQuestion(type="noul", instructions="是否需要查库？")},
)
print(res.get("need_sql"))
```

## 本地验证

```bash
uv run --extra dev ruff check .
uv run --extra dev mypy src tests
uv run --extra dev pytest --cov=tidaltolabs.agent_llm --cov-fail-under=85 -q
```

## 开源协议

[Apache-2.0](LICENSE)
