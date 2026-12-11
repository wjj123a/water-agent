import json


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


class OpenAIChatModel:
    def __init__(self, client, model_name, *, tool_definitions=None):
        self.client = client
        self.model_name = model_name
        self.tool_definitions = tool_definitions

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

        response = await self.client.chat.completions.create(**request)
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
