# TidaltoLabs Agent LLM (`agent-llm`)

借鉴 `pi-ai` 极简协议归一化思想构建的统一多模型路由层（Python `>=3.10`），以 **Wire API × Provider × ModelSpec + Slot** 三层抽象统一纳管四类能力：

- **Chat（对话与工具调用）**：`openai-completions`、`openai-responses`、`anthropic-messages`、`google-genai`（支持 `<think>` / `reasoning_content` 提取与跨模型无损切换）；
- **Decision（System 1 快速概率决策）**：通用 `systemone` 协议（兼容 Jev、Decision 系列、vLLM `/v1/systemone` 及任意第三方实现）、`chat-structured-decision`（桥接任意轻量 Chat 模型模拟）与 `noop`，全链路 Fail-Open；
- **Embedding（向量化）**：`openai-embeddings`（自动分批）；
- **Rerank（精排）**：`cohere-rerank`（兼容 Cohere / vLLM / BGE / Jina / SiliconFlow）与 `noop`。

## 本地验证

```bash
uv run --extra dev ruff check .
uv run --extra dev mypy src tests
uv run --extra dev pytest --cov -q
```
