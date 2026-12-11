import json


class OpenAIChatModel:
    def __init__(self, client, model_name, *, tool_definitions=None, stream=False):
        self.client = client
        self.model_name = model_name
        self.tool_definitions = tool_definitions
        self.stream = stream

    async def __call__(self, messages):
        request = {
            "model": self.model_name,
            "messages": [encode_message(message) for message in messages],
        }

        if self.tool_definitions:
            request["tools"] = [
                {
                    "type": "function",
                    "function": definition,
                }
                for definition in self.tool_definitions
            ]
        if self.stream:
            request["stream"] = True
        response = await self.client.chat.completions.create(**request)
        if self.stream:
            return await collect_text_stream(response)
        choice = response.choices[0]
        stop_reason = choice.finish_reason
        if stop_reason == "tool_calls":
            stop_reason = "tool_use"
        content = []
        if choice.message.content:
            content.append({"type": "text", "text": choice.message.content})
        for call in choice.message.tool_calls or []:
            arguments = (
                {} if stop_reason == "length"
                else json.loads(call.function.arguments)
            )
            content.append({
                "type": "tool_call",
                "id": call.id,
                "name": call.function.name,
                "arguments": arguments,
            })

        return {
            "role": "assistant",
            "content": content,
            "stop_reason": stop_reason,
        }


async def collect_text_stream(response):
    parts = []
    finish_reason = None
    tool_calls_buffer = {}
    async for chunk in response:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.delta.content:
            parts.append(choice.delta.content)
        if choice.finish_reason is not None:
            finish_reason = choice.finish_reason
        if choice.delta.tool_calls:
            for call in choice.delta.tool_calls:
                index = call.index
                if index not in tool_calls_buffer:
                    tool_calls_buffer[index] = {
                        "id": call.id,
                        "name": None,
                        "arguments": ""
                    }
                if call.function is None:
                    continue
                if call.function.name:
                    tool_calls_buffer[index]["name"] = call.function.name
                if call.function.arguments:
                    tool_calls_buffer[index]["arguments"] += call.function.arguments
    content = [{"type": "text", "text": "".join(parts)}] if parts else []
    for idx in sorted(tool_calls_buffer.keys()):
        data = tool_calls_buffer[idx]
        arguments = {} if finish_reason == "length" else json.loads(data["arguments"])
        content.append({
            "type": "tool_call",
            "id": data["id"],
            "name": data["name"],
            "arguments": arguments,
        })
    stop_reason = "tool_use" if finish_reason == "tool_calls" else finish_reason
    return {
        "role": "assistant",
        "content": content,
        "stop_reason": stop_reason,
    }


def encode_message(message):
    role = message["role"]
    text = "".join(block["text"] for block in message["content"] if block["type"] == "text")

    if role == "tool_result":
        return {
            "role": "tool",
            "tool_call_id": message["tool_call_id"],
            "content": text,
        }
    encoded = {"role": role, "content": text}
    calls = [block for block in message["content"] if block["type"] == "tool_call"]
    if calls:
        encoded["content"] = text or None
        encoded["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call["arguments"]),
                }
            }
            for call in calls
        ]
    return encoded
