"""OpenAI、Azure 和 Codex 共用的 Responses 输入项与事件。"""

import json

from water_agent.ai.models import ModelSpec
from water_agent.ai.providers.base import Reply, origin, text_of


def encode(spec: ModelSpec, messages: list[dict], tools: list[dict], stream: bool) -> dict:
    items: list[dict] = []
    for message in messages:
        role = message["role"]
        if role == "tool_result":
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": text_of(message)})
        elif role == "assistant":
            metadata = message.get("protocol_data", {})
            same = metadata.get("origin") == origin(spec)
            if same:
                items.extend(metadata.get("reasoning", []))
            for b in message["content"]:
                item_id = b.get("item_id") if same else None
                if b["type"] == "tool_call":
                    items.append({"type": "function_call", "call_id": b["id"], "name": b["name"],
                                  "status": "completed", **({"id": item_id} if item_id else {}),
                                  "arguments": json.dumps(b["arguments"], ensure_ascii=False)})
                elif b["text"]:
                    items.append({"type": "message", "role": "assistant", "status": "completed",
                                  "id": item_id or f"msg_water_{len(items)}",
                                  "content": [{"type": "output_text", "text": b["text"], "annotations": []}]})
        else:
            parts = []
            for b in message["content"]:
                if b["type"] == "image":
                    parts.append({"type": "input_image", "image_url": f"data:{b['mime_type']};base64,{b['data']}",
                                  "detail": "auto"})
                else:
                    parts.append({"type": "input_text", "text": b["text"]})
            items.append({"role": "developer" if role == "system" else "user", "content": parts})
    payload: dict = {"model": spec.model_id, "input": items, "store": False, "stream": stream,
                     "include": ["reasoning.encrypted_content"]}
    if tools:
        payload["tools"] = [{"type": "function", "name": t["name"], "description": t.get("description", ""),
                             "parameters": t["parameters"], "strict": False} for t in tools]
    if spec.api == "openai-codex-responses":
        payload.update(tool_choice="auto", parallel_tool_calls=True)
    return payload


def _item(reply: Reply, index: int, item: dict, final: bool) -> None:
    kind = item.get("type")
    if kind == "reasoning" and final:
        for part, block in enumerate(item.get("summary") or []):
            if block.get("type") == "summary_text" and block.get("text"):
                reply.summaries[index, part] = block["text"]
    if kind == "function_call":
        reply.tool(index, item.get("call_id"), item.get("name"), item.get("arguments") or None)
    elif kind == "message" and final:
        text = "".join(b.get("text", b.get("refusal", "")) for b in item.get("content", [])
                       if b.get("type") in ("output_text", "refusal"))
        reply.text(index, text, final=True)
    elif kind == "reasoning" and final and item.get("encrypted_content"):
        # 无状态回放需要原始 rs_* 标识。不要把明文推理内容写入会话。
        signed = {key: item[key] for key in ("type", "id", "encrypted_content", "status") if key in item}
        signed["summary"] = item.get("summary") or []
        saved = reply.metadata.setdefault("reasoning", [])
        if signed not in saved:
            saved.append(signed)
    # item.id 标识输出项，call_id 才是工具执行和回填时的关联键。
    prefix = {"message": "msg_", "function_call": "fc_"}.get(kind or "")
    item_id = item.get("id")
    if (prefix and isinstance(item_id, str) and item_id.startswith(prefix)
            and len(item_id) <= 64 and index in reply.blocks):
        reply.blocks[index]["item_id"] = item_id
        reply.metadata["has_item_ids"] = True


def feed(reply: Reply, event: dict) -> None:
    kind = event.get("type")
    index = event.get("output_index", 0)
    if kind == "response.reasoning_summary_text.delta":
        key = (index, event.get("summary_index", 0))
        reply.summaries[key] = reply.summaries.get(key, "") + event["delta"]
    elif kind in ("response.reasoning_summary_part.done", "response.reasoning_summary_text.done"):
        if text := event.get("part", event).get("text"):
            reply.summaries[index, event.get("summary_index", 0)] = text
    elif kind in ("response.output_text.delta", "response.refusal.delta"):
        reply.text(index, event["delta"])
    elif kind in ("response.output_item.added", "response.output_item.done"):
        _item(reply, index, event["item"], kind.endswith(".done"))
    elif kind == "response.function_call_arguments.delta":
        reply.tool(index, fragment=event["delta"])
    elif kind == "response.function_call_arguments.done":
        reply.tool(index, arguments=event["arguments"])
    elif kind in ("response.completed", "response.incomplete", "response.failed", "response.cancelled") or (
        not kind and "status" in event
    ):
        data = event.get("response", event)
        if data.get("error"):
            raise ValueError(data["error"].get("message", "Responses 请求失败"))
        for i, item in enumerate(data.get("output", [])):
            _item(reply, i, item, True)
        if usage := data.get("usage"):
            reply.tokens(usage["input_tokens"], usage["output_tokens"], usage.get("total_tokens"),
                         cache_read_tokens=(usage.get("input_tokens_details") or {}).get("cached_tokens"),
                         reasoning_tokens=(usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
                         cost_usd=usage.get("cost_usd"))
        reason = data.get("status") or str(kind).split(".")[-1]
        if reason == "incomplete":
            reason = (data.get("incomplete_details") or {}).get("reason", reason)
        reply.stop(reason)
