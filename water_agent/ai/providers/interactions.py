"""Google Interactions 的无状态步骤与 step.* 事件。"""

from water_agent.ai.models import ModelSpec
from water_agent.ai.providers.base import Reply, origin, system_text, text_of


def encode(spec: ModelSpec, messages: list[dict], tools: list[dict], stream: bool) -> dict:
    steps: list[dict] = []
    for message in messages:
        role = message["role"]
        if role == "user":
            steps.append({"type": "user_input", "content": [
                {"type": "text", "text": b["text"]} if b["type"] == "text" else
                {"type": "image", "mime_type": b["mime_type"], "data": b["data"]} for b in message["content"]]})
        elif role == "tool_result":
            result = {"type": "function_result", "name": message["tool_name"],
                      "call_id": message["tool_call_id"], "result": text_of(message)}
            if message.get("is_error"):
                result["is_error"] = True
            steps.append(result)
        elif role == "assistant":
            meta = message.get("protocol_data", {})
            signed = False
            if meta.get("origin") == origin(spec):
                for signature in meta.get("signatures", {}).values():
                    steps.append({"type": "thought", "signature": signature})
                    signed = True
            for b in message["content"]:
                if b["type"] == "text":
                    steps.append({"type": "model_output", "content": [{"type": "text", "text": b["text"]}]})
                else:
                    if not signed:
                        steps.append({"type": "thought", "signature": "skip_thought_signature_validator"})
                        signed = True
                    steps.append({"type": "function_call", "name": b["name"], "id": b["id"], "arguments": b["arguments"]})
    payload: dict = {"model": spec.model_id, "stream": stream, "store": False, "input": steps}
    if system := system_text(messages):
        payload["system_instruction"] = system
    if tools:
        payload["tools"] = [{"type": "function", "name": t["name"], "description": t.get("description", ""),
                             "parameters": t["parameters"]} for t in tools]
    return payload


def _step(reply: Reply, index: int, step: dict) -> None:
    kind = step["type"]
    if kind == "function_call":
        reply.tool(index, step["id"], step["name"], step.get("arguments") or None)
    elif kind == "model_output":
        text = "".join(b["text"] for b in step.get("content", []) if b["type"] == "text")
        reply.text(index, text, final=True)
    elif kind == "thought" and step.get("signature"):
        reply.metadata.setdefault("signatures", {})[str(index)] = step["signature"]


def feed(reply: Reply, event: dict) -> None:
    kind = event.get("event_type", event.get("type"))
    index = event.get("index", 0)
    if kind == "step.start":
        _step(reply, index, event["step"])
    elif kind == "step.delta":
        delta = event["delta"]
        if delta["type"] == "text":
            reply.text(index, delta["text"])
        elif delta["type"] == "arguments_delta":
            reply.tool(index, fragment=delta["arguments"])
        elif delta["type"] == "thought_signature":
            signatures = reply.metadata.setdefault("signatures", {})
            signatures[str(index)] = signatures.get(str(index), "") + delta["signature"]
    elif kind == "interaction.completed" or "status" in event:
        data = event.get("interaction", event)
        for i, step in enumerate(data.get("steps", [])):
            _step(reply, i, step)
        if usage := data.get("usage"):
            reply.tokens(usage.get("total_input_tokens", 0), usage.get("total_output_tokens", 0) +
                         usage.get("total_thought_tokens", 0), usage.get("total_tokens"),
                         cache_read_tokens=usage.get("total_cached_tokens"), reasoning_tokens=usage.get("total_thought_tokens"))
        reply.stop(data["status"])
