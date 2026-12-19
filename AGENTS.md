# AGENTS.md

本文件规定 `TidaltoLabs/agent-llm`（L0 模型与决策路由层）的开发约定。

- 所有代码注释、文档与提交说明统一使用 **简体中文**。
- 采用 PEP 420 原生命名空间包（`src/tidaltolabs/` 下严禁放置 `__init__.py`）。
- **零上游协议依赖**：严禁在依赖或源码中直接 import `tidaltolabs.agent_protocol`；外部消息对象统一经 `coerce_llm_message` 鸭子类型适配。
- 遵循通用 Wire API 命名规范（如决策协议统一命名为 `systemone`，严禁将具体模型名或厂商前缀写入协议标识）。
- **`JudgmentSpec` 安全红线**：`failure_policy` 与 `max_tokens` 必须显式指定（无默认值）；声明为 `fail_closed` 时禁止配置 `fallback`；`build_judgment_messages` 恒产 2 条消息避免历史对话诱发接话。
- **重试与流式取消红线**：`RetryPolicy` / `stream()` 绝不可吞掉 `asyncio.CancelledError`；流式一旦开始向调用方吐字（`emitted_any=True`），严禁静默切换备选模型重头拼接，必须立即上抛异常。
- **版本号映射**：正式版 Git Tag `vX.Y.Z` 对应 `X.Y.Z`；预发布 Git Tag `vX.Y.Z-beta.N` / `vX.Y.Z-rc.N` 对应 PEP 440 `X.Y.ZbN` / `X.Y.ZrcN`。
- 全量单元测试须使用 `httpx.MockTransport` 在离线条件下通过，且覆盖率 `>= 85%`。