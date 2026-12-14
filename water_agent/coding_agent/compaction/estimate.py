"""当前分支的上下文用量和估算。"""

import json
from dataclasses import asdict, dataclass

from water_agent.ai.models import ModelSpec
from water_agent.ai.usage import UsageContext, build_usage_context, calculate_context_tokens


def is_usage_valid(message: dict, current: UsageContext | None) -> bool:
    return (message.get("role") == "assistant" and message.get("stop_reason") not in ("error", "aborted")
            and calculate_context_tokens(message.get("usage")) > 0
            and (current is None or message.get("usage_context") == asdict(current)))


@dataclass(frozen=True)
class ContextUsageEstimate:
    tokens: int
    usage_tokens: int
    trailing_tokens: int
    last_usage_index: int | None


def _text_units(value: str) -> int:
    # 用四分之一 token 作为估算单位，整条消息合计后只取整一次。
    if value.isascii():
        return len(value)
    return sum(1 if char.isascii() else 4 for char in value)


def estimate_tokens(message: dict) -> int:
    """在缺少实际用量时粗估文本、图片和工具调用。"""
    units = 0
    for block in message["content"]:
        kind = block["type"]
        if kind == "text":
            units += _text_units(block["text"])
        elif kind == "image":
            units += 4 * 1200
        elif kind == "tool_call":
            arguments = json.dumps(block["arguments"], ensure_ascii=False, separators=(",", ":"))
            units += _text_units(block["name"]) + _text_units(arguments)
    return (units + 3) // 4


def _estimate_tool_tokens(tool_definitions: list[dict] | None) -> int:
    if not tool_definitions:
        return 0
    tools = [{"type": "function", "function": item} for item in tool_definitions]
    serialized = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
    return (_text_units(serialized) + 3) // 4


def estimate_context_tokens(
    messages: list[dict], *, tool_definitions: list[dict] | None = None, model: ModelSpec | None = None,
) -> ContextUsageEstimate:
    """倒序扫描，找到最近一次可信用量就停止，避免重复累计之前的请求。"""
    current = build_usage_context(model, tool_definitions, messages) if model else None
    trailing = 0
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if is_usage_valid(message, current):
            reported = calculate_context_tokens(message.get("usage"))
            return ContextUsageEstimate(reported + trailing, reported, trailing, index)
        trailing += estimate_tokens(message)
    # 没有历史用量时单独计入工具声明。最近的实际用量通常已包含当时的声明。
    trailing += _estimate_tool_tokens(tool_definitions)
    return ContextUsageEstimate(trailing, 0, trailing, None)
