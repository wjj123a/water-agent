"""Pi TranscriptContext 及 Radius 使用的原生消息事件。"""

from water_agent.ai.models import ModelSpec
from water_agent.ai.providers.base import Reply, system_text


def encode(spec: ModelSpec, messages: list[dict], tools: list[dict], stream: bool) -> dict:
    transcript: list[dict] = []
    system = system_text(messages)
    if system or tools:
        first: dict = {"role": "system", "content": system, "timestamp": 0}
        if tools:
            first["toolsAdded"] = tools
        transcript.append(first)
    for message in messages:
        role = message["role"]
        if role == "system":
            continue
        content: list[dict] = []
        for b in message["content"]:
            if b["type"] == "image":
                content.append({"type": "image", "mimeType": b["mime_type"], "data": b["data"]})
            elif b["type"] == "tool_call":
                block = {"type": "toolCall", "id": b["id"], "name": b["name"], "arguments": b["arguments"]}
                if "arguments_error" in b:
                    block["argumentsError"] = b["arguments_error"]
                content.append(block)
            else:
                content.append({"type": "text", "text": b["text"]})
        item: dict = {"role": role, "content": content, "timestamp": 0}
        if role == "tool_result":
            item.update(role="toolResult", toolCallId=message["tool_call_id"], toolName=message["tool_name"],
                        isError=message.get("is_error", False))
        elif role == "assistant":
            usage = message.get("usage", {})
            reason = message.get("stop_reason", "stop")
            item.update(api=spec.api, provider=spec.provider, model=spec.model_id,
                        stopReason="toolUse" if reason == "tool_use" else reason,
                        usage={"input": usage.get("input_tokens", 0), "output": usage.get("output_tokens", 0),
                               "totalTokens": usage.get("total_tokens", 0), "cacheRead": 0, "cacheWrite": 0,
                               "cost": dict.fromkeys(("input", "output", "cacheRead", "cacheWrite", "total"), 0)})
        transcript.append(item)
    return {"model": spec.model_id, "context": {"messages": transcript}, "options": {}}


def feed(reply: Reply, event: dict) -> None:
    kind = event["type"]
    index = event.get("contentIndex", 0)
    if kind == "text_delta":
        reply.text(index, event["delta"])
    elif kind == "text_end":
        reply.text(index, event["content"], final=True)
    elif kind == "toolcall_start":
        reply.tool(index, event["id"], event["toolName"])
    elif kind == "toolcall_delta":
        reply.tool(index, fragment=event["delta"])
    elif kind == "toolcall_end":
        call = event["toolCall"]
        block = reply.tool(index, call["id"], call["name"], call["arguments"])
        if call.get("argumentsError"):
            block["arguments_error"] = "工具参数必须是有效的 JSON 对象，请重新生成完整参数。"
    elif kind in ("done", "error"):
        if usage := event.get("usage"):
            reply.tokens(usage["input"] + usage.get("cacheRead", 0) + usage.get("cacheWrite", 0),
                         usage["output"], usage.get("totalTokens"), cache_read_tokens=usage.get("cacheRead"),
                         cache_write_tokens=usage.get("cacheWrite"))
        if kind == "error" and event.get("reason") != "aborted":
            raise ValueError(event.get("errorMessage") or "Pi 请求失败")
        reply.stop(event["reason"])
