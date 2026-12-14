"""Amazon Bedrock Converse 与 ConverseStream。二进制帧由 botocore 解析。"""

import base64

from water_agent.ai.models import ModelSpec
from water_agent.ai.providers.base import Reply, append_turn, system_text, text_of


def encode(spec: ModelSpec, messages: list[dict], tools: list[dict], stream: bool) -> dict:
    turns: list[dict] = []
    for message in messages:
        role = message["role"]
        if role == "system":
            continue
        if role == "tool_result":
            append_turn(turns, "user", [{"toolResult": {
                "toolUseId": message["tool_call_id"], "content": [{"text": text_of(message)}],
                "status": "error" if message.get("is_error") else "success",
            }}])
            continue
        parts: list[dict] = []
        for b in message["content"]:
            if b["type"] == "tool_call":
                parts.append({"toolUse": {"toolUseId": b["id"], "name": b["name"], "input": b["arguments"]}})
            elif b["type"] == "image":
                parts.append({"image": {"format": b["mime_type"].split("/")[-1],
                                        "source": {"bytes": base64.b64decode(b["data"], validate=True)}}})
            elif b["text"]:
                parts.append({"text": b["text"]})
        append_turn(turns, role, parts)
    payload: dict = {"modelId": spec.model_id, "messages": turns}
    if system := system_text(messages):
        payload["system"] = [{"text": system}]
    if tools:
        payload["toolConfig"] = {"tools": [{"toolSpec": {
            "name": t["name"], "description": t.get("description") or t["name"], "inputSchema": {"json": t["parameters"]},
        }} for t in tools]}
    return payload


def feed(reply: Reply, event: dict) -> None:
    if "output" in event:
        for i, b in enumerate(event["output"]["message"]["content"]):
            if "text" in b:
                reply.text(i, b["text"])
            elif "toolUse" in b:
                tool = b["toolUse"]
                reply.tool(i, tool["toolUseId"], tool["name"], tool["input"])
        reply.stop(event["stopReason"])
    elif "contentBlockStart" in event:
        start = event["contentBlockStart"]
        if tool := start["start"].get("toolUse"):
            reply.tool(start["contentBlockIndex"], tool["toolUseId"], tool["name"])
    elif "contentBlockDelta" in event:
        change = event["contentBlockDelta"]
        delta = change["delta"]
        if "text" in delta:
            reply.text(change["contentBlockIndex"], delta["text"])
        elif "toolUse" in delta:
            reply.tool(change["contentBlockIndex"], fragment=delta["toolUse"]["input"])
    elif "messageStop" in event:
        reply.stop(event["messageStop"]["stopReason"])
    for key, data in event.items():
        if key.endswith("Exception"):
            raise ValueError(data.get("message", key))
    if usage := event.get("metadata", event).get("usage"):
        read, write = usage.get("cacheReadInputTokens", 0), usage.get("cacheWriteInputTokens", 0)
        reply.tokens(usage["inputTokens"] + read + write, usage["outputTokens"], usage.get("totalTokens"),
                     cache_read_tokens=read, cache_write_tokens=write)
