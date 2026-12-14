"""跨协议回复归一化。只有完整结束的回复才能产生可执行工具调用。"""

import json
from dataclasses import dataclass, field
from typing import Any

from water_agent.agent.messages import validate_message
from water_agent.providers.model_registry import ModelSpec
from water_agent.providers.openai_chat import _decode_tool_call, build_model_error


class ProviderError(RuntimeError):
    status_code: int | None = None
    response: Any = None

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code


def check_error(event: dict) -> None:
    """识别服务端正常建连后在事件流中返回的错误，保留上下文溢出代码。"""
    detail = event.get("error")
    if event.get("type") == "response.failed":
        detail = event.get("response", {}).get("error") or detail
    if not detail and event.get("type", event.get("event_type")) == "error" and "reason" not in event:
        detail = event
    if detail:
        if not isinstance(detail, dict):
            raise ProviderError("模型返回错误")
        code = detail.get("code") or detail.get("type") or detail.get("status")
        raise ProviderError(detail.get("message") or "模型返回错误", str(code) if code else None)


def text_of(message: dict) -> str:
    return "".join(b["text"] for b in message["content"] if b["type"] == "text")


def system_text(messages: list[dict]) -> str:
    return "\n\n".join(text_of(m) for m in messages if m["role"] == "system")


def append_turn(turns: list[dict], role: str, content: list[dict], key: str = "content") -> None:
    """连续工具回执合为一次用户输入，保留原调用顺序。"""
    if not content:
        return
    if turns and turns[-1]["role"] == role:
        turns[-1][key].extend(content)
    else:
        turns.append({"role": role, key: content})


def origin(spec: ModelSpec) -> list[str]:
    return [spec.provider, spec.model_id, spec.api]


@dataclass
class Reply:
    spec: ModelSpec
    blocks: dict[int, dict] = field(default_factory=dict)
    deltas: list[str] = field(default_factory=list)
    usage: dict | None = None
    reason: str | None = None
    pending_reason: str | None = None
    metadata: dict = field(default_factory=dict)
    summaries: dict[tuple[int, int], str] = field(default_factory=dict)

    def text(self, index: int, value: str, *, final: bool = False) -> None:
        if not value:
            return
        block = self.blocks.setdefault(index, {"type": "text", "text": ""})
        if final and block["text"]:
            # Responses 的 done 和 completed 常常再次给出完整文本。
            if not value.startswith(block["text"]):
                return
            value = value[len(block["text"]):]
        if value:
            block["text"] += value
            self.deltas.append(value)

    def tool(self, index: int, call_id=None, name=None, arguments: Any = None, *, fragment: str | None = None) -> dict:
        block = self.blocks.setdefault(index, {"type": "tool_call", "id": "", "name": "", "raw": ""})
        if block["type"] != "tool_call":
            raise ValueError("工具调用与文本块下标冲突")
        if call_id:
            block["id"] = call_id
        if name:
            block["name"] = name
        if arguments is not None:
            block["raw"] = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
        if fragment is not None:
            block["raw"] += fragment
        return block

    def tokens(self, inputs: int = 0, outputs: int = 0, total: int | None = None, **details) -> None:
        self.usage = {"input_tokens": inputs, "output_tokens": outputs, "total_tokens": total or inputs + outputs}
        self.usage.update({k: v for k, v in details.items() if v is not None and (v or k == "cost_usd")})

    def stop(self, reason: str) -> None:
        if reason in ("stop", "end_turn", "stop_sequence", "completed", "STOP", "finish"):
            self.reason = "stop"
        elif reason in ("tool_use", "toolUse", "tool_calls", "requires_action"):
            self.reason = "tool_use"
        elif reason in ("length", "model_length", "max_tokens", "max_output_tokens", "MAX_TOKENS", "incomplete",
                        "model_context_window_exceeded"):
            self.reason = "length"
        elif reason in ("content_filter", "content_filtered", "guardrail_intervened", "SAFETY", "RECITATION",
                        "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY", "refusal"):
            self.reason = "content_filter"
        elif reason in ("aborted", "cancelled", "canceled"):
            self.reason = "aborted"
        else:
            raise ValueError(f"模型未正常结束（{reason}）")

    def failure(self, error: Exception) -> dict:
        text = "".join(b["text"] for b in self.blocks.values() if b["type"] == "text")
        message = build_model_error(error, text=text, partial=bool(self.blocks))
        if self.usage is not None:
            message["usage"] = self.usage
        return message

    def finish(self) -> dict:
        if self.reason is None:
            raise ValueError("模型流意外结束，未收到结束事件")
        content = []
        calls = 0
        for i in sorted(self.blocks):
            block = self.blocks[i]
            if block["type"] == "text":
                content.append(block)
            elif self.reason not in ("content_filter", "aborted"):
                call = _decode_tool_call(block["id"], block["name"], block["raw"], truncated=self.reason == "length")
                for key in ("signature", "item_id", "arguments_error"):
                    if key in block:
                        call[key] = block[key]
                content.append(call)
                calls += 1
        if self.reason == "tool_use" and not calls:
            raise ValueError("模型声明调用工具但没有返回工具块")
        if calls and self.reason == "stop":
            self.reason = "tool_use"
        result: dict = {"role": "assistant", "stop_reason": self.reason, "content": content}
        if self.summaries:
            result["reasoning_summary"] = "\n".join(self.summaries[k] for k in sorted(self.summaries))
        if self.usage is not None:
            result["usage"] = self.usage
        if self.metadata:
            result["protocol_data"] = {"origin": origin(self.spec), **self.metadata}
        validate_message(result)
        return result
