"""Pi 的 mistral-conversations 使用 Mistral Chat Completions。"""

import hashlib
import json
import re

from water_agent.ai.models import ModelSpec
from water_agent.ai.providers.base import Reply
from water_agent.ai.providers.openai_chat import encode_message


def _id(value: str) -> str:
    if re.fullmatch("[a-zA-Z0-9]{9}", value):
        return value
    return hashlib.sha256(value.encode()).hexdigest()[:9]


def encode(spec: ModelSpec, messages: list[dict], tools: list[dict], stream: bool) -> dict:
    encoded = []
    for message in messages:
        item = encode_message(message)
        if isinstance(item.get("content"), list):
            for part in item["content"]:
                if part["type"] == "image_url":
                    part["image_url"] = part["image_url"]["url"]
        for call in item.get("tool_calls", []):
            call["id"] = _id(call["id"])
        if item["role"] == "tool":
            item["tool_call_id"] = _id(item["tool_call_id"])
            item["name"] = message["tool_name"]
        if item.get("content") is None:
            item.pop("content")
        encoded.append(item)
    payload: dict = {"model": spec.model_id, "messages": encoded, "stream": stream}
    if tools:
        payload["tools"] = [{"type": "function", "function": t} for t in tools]
    return payload


def feed(reply: Reply, event: dict) -> None:
    for choice in event.get("choices", [])[:1]:
        data = choice.get("delta") or choice.get("message") or {}
        content = data.get("content") or ""
        if isinstance(content, str):
            reply.text(-1, content)
        else:
            for block in content:
                if isinstance(block, str):
                    reply.text(-1, block)
                elif block.get("type") == "text":
                    reply.text(-1, block["text"])
        for i, call in enumerate(data.get("tool_calls") or []):
            fn = call.get("function") or {}
            raw = fn.get("arguments")
            index = call.get("index")
            if index is None:
                index = next((k for k, b in reply.blocks.items() if call.get("id") and b.get("id") == call["id"]),
                             max(reply.blocks, default=-1) + 1 if call.get("id") else i)
            wire_id = call.get("id")
            if not wire_id or wire_id == "null":
                wire_id = reply.blocks.get(index, {}).get("id") or _id(f"call:{index}")
            reply.tool(index, wire_id, fn.get("name"), fragment=(
                raw if isinstance(raw, str) else json.dumps(raw) if raw is not None else None))
        if reason := choice.get("finish_reason"):
            reply.stop(reason)
    if usage := event.get("usage"):
        reply.tokens(usage["prompt_tokens"], usage["completion_tokens"], usage.get("total_tokens"))
