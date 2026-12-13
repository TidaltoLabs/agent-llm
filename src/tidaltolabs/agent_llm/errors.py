"""agent-llm 领域异常定义模块。"""

from __future__ import annotations


class LlmError(RuntimeError):
    """模型调用或路由层统一异常，携带结构化 error_code 与可重试标记。"""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        status_code: int = 500,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        """初始化模型异常实例。"""
        self.error_code = error_code
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after
        super().__init__(f"[{error_code}] {message}")


class ProviderConfigError(LlmError):
    """供应商配置或环境变量占位符解析失败异常。"""

    def __init__(self, message: str) -> None:
        super().__init__("PROVIDER_CONFIG_ERROR", message, status_code=400, retryable=False)


class ModelNotFoundError(LlmError):
    """请求的模型标识未在注册表中找到异常。"""

    def __init__(self, model_id: str) -> None:
        super().__init__("MODEL_NOT_FOUND", f"未找到模型定义: {model_id}", status_code=404, retryable=False)


class SlotNotFoundError(LlmError):
    """请求的逻辑槽位未配置或模型类型不匹配异常。"""

    def __init__(self, slot: str, expected_kind: str | None = None) -> None:
        detail = f"逻辑槽位未配置或类型不匹配: {slot}"
        if expected_kind:
            detail += f"（期望类型={expected_kind}）"
        super().__init__("SLOT_NOT_FOUND", detail, status_code=404, retryable=False)


class UnsupportedWireApiError(LlmError):
    """未注册对应 Wire API 协议适配器异常。"""

    def __init__(self, kind: str, api: str) -> None:
        super().__init__(
            "UNSUPPORTED_WIRE_API",
            f"未注册协议适配器: kind={kind}, api={api}",
            status_code=400,
            retryable=False,
        )
