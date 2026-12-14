"""Anthropic Messages 的内容块和增量。"""

from water_agent.ai.models import ModelSpec
from water_agent.ai.providers.base import Reply, append_turn, system_text, text_of


def encode(spec: ModelSpec, messages: list[dict], tools: list[dict], stream: bool) -> dict:
    turns: list[dict] = []
    for message in messages:
        role = message["role"]
        if role == "system":
            continue
        if role == "tool_result":
            append_turn(turns, "user", [{"type": "tool_result", "tool_use_id": message["tool_call_id"],
                                         "content": text_of(message), "is_error": message.get("is_error", False)}])
            continue
        parts: list[dict] = []
        for b in message["content"]:
            if b["type"] == "tool_call":
                parts.append({"type": "tool_use", "id": b["id"], "name": b["name"], "input": b["arguments"]})
            elif b["type"] == "image":
                parts.append({"type": "image", "source": {"type": "base64", "media_type": b["mime_type"], "data": b["data"]}})
            elif b["text"]:
                parts.append({"type": "text", "text": b["text"]})
        append_turn(turns, role, parts)
    # Messages 要求显式 max_tokens。未声明上限时只申请 4096 个输出 token。
    payload: dict = {"model": spec.model_id, "stream": stream, "messages": turns,
                     "max_tokens": min(spec.max_output_tokens or 4096, 4096)}
    if system := system_text(messages):
        payload["system"] = system
    if tools:
        payload["tools"] = [{"name": t["name"], "description": t.get("description", ""),
                             "input_schema": t["parameters"]} for t in tools]
    return payload


def _content(reply: Reply, index: int, block: dict, streaming: bool) -> None:
    if block["type"] == "text":
        reply.text(index, block.get("text", ""))
    elif block["type"] == "tool_use":
        args = block.get("input")
        reply.tool(index, block["id"], block["name"], None if streaming and args == {} else args)


def _usage(reply: Reply, data: dict) -> None:
    old = reply.usage or {}
    inputs = old.get("input_tokens", 0)
    if "input_tokens" in data:
        inputs = data["input_tokens"] + data.get("cache_read_input_tokens", 0) + data.get("cache_creation_input_tokens", 0)
    reply.tokens(inputs, data.get("output_tokens", old.get("output_tokens", 0)),
                 cache_read_tokens=data.get("cache_read_input_tokens", old.get("cache_read_tokens")),
                 cache_write_tokens=data.get("cache_creation_input_tokens", old.get("cache_write_tokens")))


def feed(reply: Reply, event: dict) -> None:
    kind = event["type"]
    if kind == "message":
        for i, block in enumerate(event["content"]):
            _content(reply, i, block, False)
        if event.get("usage"):
            _usage(reply, event["usage"])
        reply.stop(event["stop_reason"])
    elif kind == "message_start":
        if usage := event["message"].get("usage"):
            _usage(reply, usage)
    elif kind == "content_block_start":
        _content(reply, event["index"], event["content_block"], True)
    elif kind == "content_block_delta":
        delta = event["delta"]
        if delta["type"] == "text_delta":
            reply.text(event["index"], delta["text"])
        elif delta["type"] == "input_json_delta":
            reply.tool(event["index"], fragment=delta["partial_json"])
    elif kind == "content_block_stop":
        block = reply.blocks.get(event["index"], {})
        if block.get("raw") == "":
            block["raw"] = "{}"
    elif kind == "message_delta":
        if event.get("usage"):
            _usage(reply, event["usage"])
        if reason := event["delta"].get("stop_reason"):
            reply.pending_reason = reason
    elif kind == "message_stop" and reply.pending_reason:
        reply.stop(reply.pending_reason)
