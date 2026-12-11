import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from agent.loop import run_agent
from providers.openai_chat import OpenAIChatModel


def completion(text, finish_reason, tool_calls=None):
    choice = SimpleNamespace(
        message=SimpleNamespace(content=text, tool_calls=tool_calls),
        finish_reason=finish_reason,
    )
    return SimpleNamespace(choices=[choice])


def make_client(*responses):
    create = AsyncMock(side_effect=responses)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, create


def text_chunk(text=None, finish_reason=None):
    choice = SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice])


async def stream_chunks(*chunks):
    for chunk in chunks:
        yield chunk


class OpenAIChatModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_run_sends_text_history_and_receives_assistant_message(self):
        client, create = make_client(completion("Hello!", "stop"))
        adapter = OpenAIChatModel(client=client, model_name="test-model")
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "Be concise."}]},
            {"role": "user", "content": [{"type": "text", "text": "Remember me."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "I remember."}]},
            {
                "role": "user",
                "content": [{"type": "text", "text": "Say"}, {"type": "text", "text": " hello."}],
            },
        ]

        history = await run_agent(messages, adapter, {})

        create.assert_awaited_once_with(
            model="test-model",
            messages=[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Remember me."},
                {"role": "assistant", "content": "I remember."},
                {"role": "user", "content": "Say hello."},
            ],
        )
        self.assertEqual(history, [*messages, {
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello!"}],
            "stop_reason": "stop",
        }])

    async def test_preserves_partial_text_and_length_stop_reason(self):
        client, _ = make_client(completion("The answer is", "length"))
        adapter = OpenAIChatModel(client=client, model_name="test-model")
        messages = [{"role": "user", "content": [{"type": "text", "text": "What is the answer?"}]}]

        reply = await adapter(messages)

        self.assertEqual(reply, {
            "role": "assistant",
            "content": [{"type": "text", "text": "The answer is"}],
            "stop_reason": "length",
        })

    async def test_tool_call_round_trip_with_agent(self):
        definition = {
            "name": "add",
            "description": "Add two integers.",
            "parameters": {
                "type": "object",
                "properties": {"left": {"type": "integer"}, "right": {"type": "integer"}},
                "required": ["left", "right"],
            },
        }
        wire_call = SimpleNamespace(
            id="call-add",
            type="function",
            function=SimpleNamespace(name="add", arguments='{"left": 2, "right": 3}'),
        )
        client, create = make_client(
            completion(None, "tool_calls", [wire_call]),
            completion("The result is 5.", "stop"),
        )
        adapter = OpenAIChatModel(client=client, model_name="test-model", tool_definitions=[definition])
        user = {"role": "user", "content": [{"type": "text", "text": "What is 2 + 3?"}]}

        async def add(left, right):
            return [{"type": "text", "text": str(left + right)}]

        history = await run_agent([user], adapter, {"add": add})

        self.assertEqual(create.await_count, 2)
        first_request, second_request = [entry.kwargs for entry in create.await_args_list]
        expected_tools = [{"type": "function", "function": definition}]
        self.assertEqual(first_request, {
            "model": "test-model",
            "messages": [{"role": "user", "content": "What is 2 + 3?"}],
            "tools": expected_tools,
        })
        self.assertEqual(second_request["model"], "test-model")
        self.assertEqual(second_request["tools"], expected_tools)
        wire_user, wire_assistant, wire_result = second_request["messages"]
        self.assertEqual(wire_user, first_request["messages"][0])
        self.assertEqual(wire_assistant["role"], "assistant")
        self.assertIsNone(wire_assistant["content"])
        resent_call, = wire_assistant["tool_calls"]
        self.assertEqual(resent_call["id"], "call-add")
        self.assertEqual(resent_call["type"], "function")
        self.assertEqual(resent_call["function"]["name"], "add")
        self.assertEqual(json.loads(resent_call["function"]["arguments"]), {"left": 2, "right": 3})
        self.assertEqual(wire_result, {"role": "tool", "tool_call_id": "call-add", "content": "5"})

        assistant = {
            "role": "assistant",
            "content": [
                {"type": "tool_call", "id": "call-add", "name": "add", "arguments": {"left": 2, "right": 3}},
            ],
            "stop_reason": "tool_use",
        }
        result = {
            "role": "tool_result",
            "tool_call_id": "call-add",
            "tool_name": "add",
            "content": [{"type": "text", "text": "5"}],
            "is_error": False,
        }
        final = {
            "role": "assistant",
            "content": [{"type": "text", "text": "The result is 5."}],
            "stop_reason": "stop",
        }
        self.assertEqual(history, [user, assistant, result, final])

    async def test_agent_run_collects_streamed_text(self):
        stream = stream_chunks(
            text_chunk(),
            text_chunk("Hello"),
            text_chunk("!"),
            text_chunk(finish_reason="stop"),
        )
        client, create = make_client(stream)
        adapter = OpenAIChatModel(client=client, model_name="test-model", stream=True)
        messages = [{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}]

        history = await run_agent(messages, adapter, {})

        create.assert_awaited_once_with(
            model="test-model",
            messages=[{"role": "user", "content": "Say hello."}],
            stream=True,
        )
        self.assertEqual(history, [*messages, {
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello!"}],
            "stop_reason": "stop",
        }])

    async def test_stream_preserves_length_reason_after_empty_choices(self):
        stream = stream_chunks(
            text_chunk("The answer"),
            text_chunk(" is", finish_reason="length"),
            SimpleNamespace(choices=[]),
        )
        client, _ = make_client(stream)
        adapter = OpenAIChatModel(client=client, model_name="test-model", stream=True)
        messages = [{"role": "user", "content": [{"type": "text", "text": "What is the answer?"}]}]

        reply = await adapter(messages)

        self.assertEqual(reply, {
            "role": "assistant",
            "content": [{"type": "text", "text": "The answer is"}],
            "stop_reason": "length",
        })
