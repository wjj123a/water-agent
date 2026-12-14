"""Gemini GenerateContent 和 Vertex AI 共用的 parts 编码。"""

import re
from uuid import uuid4

from water_agent.ai.models import ModelSpec
from water_agent.ai.providers.base import Reply, append_turn, origin, system_text, text_of


def encode(spec: ModelSpec, messages: list[dict], tools: list[dict], stream: bool) -> dict:
    turns: list[dict] = []
    ids: dict[str, str] = {}
    version = re.search(r"gemini(?:-live)?-(\d+)", spec.model_id.lower())
    needs_id = spec.model_id.startswith(("claude-", "gpt-oss-")) or (version and int(version[1]) >= 3)
    for message in messages:
        role = message["role"]
        if role == "system":
            continue
        if role == "tool_result":
            key = "error" if message.get("is_error") else "output"
            result: dict = {"name": message["tool_name"], "response": {key: text_of(message)}}
            if message["tool_call_id"] in ids:
                result["id"] = ids[message["tool_call_id"]]
            append_turn(turns, "user", [{"functionResponse": result}], "parts")
            continue
        parts: list[dict] = []
        same = message.get("protocol_data", {}).get("origin") == origin(spec)
        for b in message["content"]:
            if b["type"] == "tool_call":
                fn = {"name": b["name"], "args": b["arguments"]}
                if needs_id:
                    ids[b["id"]] = fn["id"] = b["id"]
                part = {"functionCall": fn}
            elif b["type"] == "image":
                part = {"inlineData": {"mimeType": b["mime_type"], "data": b["data"]}}
            else:
                part = {"text": b["text"]}
            if same and b.get("signature"):
                part["thoughtSignature"] = b["signature"]
            parts.append(part)
        append_turn(turns, "model" if role == "assistant" else "user", parts, "parts")
    payload: dict = {"contents": turns}
    if system := system_text(messages):
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    if tools:
        payload["tools"] = [{"functionDeclarations": [
            {"name": t["name"], "description": t.get("description", ""), "parametersJsonSchema": t["parameters"]}
            for t in tools]}]
    return payload


def feed(reply: Reply, event: dict) -> None:
    if event.get("promptFeedback", {}).get("blockReason"):
        reply.stop("content_filter")
    for candidate in event.get("candidates", [])[:1]:
        for part in candidate.get("content", {}).get("parts", []):
            if part.get("thought"):
                continue
            i = len(reply.blocks)
            if fn := part.get("functionCall"):
                block = reply.tool(i, fn.get("id") or "call_" + uuid4().hex, fn["name"], fn.get("args", {}))
            elif part.get("text"):
                if i and reply.blocks[i-1]["type"] == "text" and "signature" not in reply.blocks[i-1]:
                    i -= 1
                reply.text(i, part["text"])
                block = reply.blocks[i]
            else:
                continue
            if signature := part.get("thoughtSignature"):
                reply.metadata["signed"] = True
                block["signature"] = signature
        if reason := candidate.get("finishReason"):
            reply.stop(reason)
    if usage := event.get("usageMetadata"):
        reply.tokens(usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0) +
                     usage.get("thoughtsTokenCount", 0), usage.get("totalTokenCount"),
                     cache_read_tokens=usage.get("cachedContentTokenCount"), reasoning_tokens=usage.get("thoughtsTokenCount"))
