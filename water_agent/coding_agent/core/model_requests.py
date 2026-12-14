"""每次模型调用独立退避。工具调度、上下文溢出恢复仍由 Agent 循环负责。"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from water_agent.ai.options import ModelOptions, wire_options
from water_agent.ai.providers.openai_chat import build_model_error
from water_agent.ai.registry import RegisteredModel
from water_agent.ai.usage import TokenPrices
from water_agent.coding_agent.compaction import is_context_overflow
from water_agent.coding_agent.session.usage import UsageStats


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    base_delay_ms: int = 2000
    max_delay_ms: int = 60000

    def __post_init__(self) -> None:
        for name in ("max_retries", "base_delay_ms", "max_delay_ms"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} 必须为非负整数")

    @classmethod
    def parse(cls, value: "RetryPolicy | dict | None") -> "RetryPolicy":
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if not isinstance(value, dict):
            raise ValueError("retry 必须为对象")
        try:
            return cls(**value)
        except TypeError:
            raise ValueError("retry 必须是有效的重试配置") from None


def can_retry(reply: dict) -> bool:
    if (reply.get("stop_reason") != "error" or reply.get("content")
            or getattr(reply, "partial", False) or is_context_overflow(reply)):
        return False
    status = getattr(reply, "status", None)
    code = str(reply.get("error_code", "")).lower()
    if code in {"insufficient_quota", "invalid_api_key", "authentication_error", "billing_hard_limit_reached"}:
        return False
    if status is not None:
        return status in {408, 429, 500, 502, 503, 504, 529}
    return getattr(reply, "transient", False) or code in {
        "408", "429", "500", "502", "503", "504", "529", "rate_limit_error", "rate_limit_exceeded",
        "overloaded_error", "server_error", "throttlingexception", "serviceunavailableexception",
        "resource_exhausted", "unavailable", "timeout", "connection_error",
    }


def request_model(model: Callable, options: ModelOptions, policy: RetryPolicy, usage: UsageStats,
                  on_event: Callable[[dict], None] | None) -> Callable:
    spec = model.spec if isinstance(model, RegisteredModel) else None
    fields = wire_options(spec, options) if spec else {}
    prices = spec.pricing if spec and isinstance(spec.pricing, TokenPrices) else None

    async def invoke(messages: list[dict], **kwargs) -> dict:
        if fields:
            kwargs["request_options"] = fields
        summary = not kwargs.get("allow_tools", True)
        emitted = False
        callback = kwargs.get("on_text_delta")
        if callback is not None:
            def emit(text: str) -> None:
                nonlocal emitted
                emitted = emitted or bool(text)
                callback(text)
            kwargs["on_text_delta"] = emit
        retries = 0
        success = False
        delay = min(policy.base_delay_ms, policy.max_delay_ms)
        try:
            while True:
                try:
                    reply = await model(messages, **kwargs)
                except (TimeoutError, ConnectionError, httpx.TransportError) as error:
                    if emitted:
                        raise
                    reply = build_model_error(error)
                usage.record(reply.get("usage"), prices, summary=summary, retry=retries > 0)
                success = reply.get("stop_reason") not in ("error", "aborted")
                if emitted or retries >= policy.max_retries or not can_retry(reply):
                    if on_event and reply.get("reasoning_summary"):
                        on_event({"type": "reasoning_summary", "text": reply["reasoning_summary"]})
                    return reply
                wait = max(delay, getattr(reply, "retry_after_ms", 0))
                if wait > policy.max_delay_ms:
                    return reply
                retries += 1
                if on_event:
                    on_event({"type": "auto_retry_start", "attempt": retries, "max_attempts": policy.max_retries,
                              "delay_ms": wait, "summary": summary})
                await asyncio.sleep(wait / 1000)
                delay = min(delay * 2, policy.max_delay_ms)
        finally:
            if retries and on_event:
                on_event({"type": "auto_retry_end", "attempt": retries, "success": success, "summary": summary})

    return invoke
