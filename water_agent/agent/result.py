"""进程内调用和终端模式共同使用的最终回答。"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True)
class AgentResult:
    text: str
    stop_reason: str
    usage: dict | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @classmethod
    def from_history(cls, history: list[dict]) -> Self:
        if not history or history[-1].get("role") != "assistant":
            return cls("", "error", error="未收到最终助手回复。")
        reply = history[-1]
        reason = reply.get("stop_reason") or "stop"
        error = None
        if reason in ("error", "aborted"):
            error = reply.get("error_message") or "模型请求失败或中止"
        elif reason == "content_filter":
            error = "模型回复被内容过滤器拦截。"
        elif reason == "length":
            error = "模型达到输出长度限制，回复已截断。"
        text = "".join(block["text"] for block in reply["content"] if block["type"] == "text")
        return cls(text, reason, deepcopy(reply.get("usage")), error)

    def end_event(self) -> dict:
        event: dict = {"type": "agent_end", "ok": self.ok, "stop_reason": self.stop_reason, "text": self.text}
        if self.usage is not None:
            event["usage"] = deepcopy(self.usage)
        return event
