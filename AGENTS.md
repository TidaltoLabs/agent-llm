# AGENTS.md

本文件规定 `TidaltoLabs/agent-llm`（L0 模型与决策路由层）的开发约定。

- 所有代码注释、文档与提交说明统一使用 **简体中文**。
- 采用 PEP 420 原生命名空间包（`src/tidaltolabs/` 下严禁放置 `__init__.py`）。
- 遵循通用 Wire API 命名规范（如决策协议统一命名为 `systemone`，严禁将具体模型名或厂商前缀写入协议标识）。
- 全量单元测试须使用 `httpx.MockTransport` 在离线条件下通过，且覆盖率 `>= 85%`。
