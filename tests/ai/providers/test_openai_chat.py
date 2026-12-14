import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

from water_agent.agent.loop import run_agent
from water_agent.ai.providers.openai_chat import OpenAIChatModel
from water_agent.coding_agent.extensions import ExtensionAPI
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore

ADD_DEFINITION = {
    "name": "add",
    "description": "Add two integers.",
    "parameters": {
        "type": "object",
        "properties": {"left": {"type": "integer"}, "right": {"type": "integer"}},
        "required": ["left", "right"],
    },
}


def completion(text, finish_reason, tool_calls=None, *, usage=None):
    choice = SimpleNamespace(
        message=SimpleNamespace(content=text, tool_calls=tool_calls),
        finish_reason=finish_reason,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def make_client(*responses):
    create = AsyncMock(side_effect=responses)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, create


def text_chunk(text=None, finish_reason=None):
    choice = SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None), finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice])


def tool_chunk(index, arguments=None, *, call_id=None, name=None):
    function = SimpleNamespace(name=name, arguments=arguments) if name is not None or arguments is not None else None
    call = SimpleNamespace(
        index=index,
        id=call_id,
        function=function,
    )
    choice = SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[call]), finish_reason=None)
    return SimpleNamespace(choices=[choice])


async def stream_chunks(*chunks):
    for chunk in chunks:
        yield chunk


def read_call(call_id, arguments):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name="read", arguments=arguments))


class ToolArgumentDecodingTests(unittest.IsolatedAsyncioTestCase):
    async def test_mixed_batch_reports_error_and_allows_correction_in_both_modes(self):
        for streamed in (False, True):
            with self.subTest(streamed=streamed), TemporaryDirectory() as directory:
                path = Path(directory) / "session.jsonl"
                if streamed:
                    client, create = make_client(
                        stream_chunks(
                            tool_chunk(0, '{"private":', call_id="bad", name="read"),
                            tool_chunk(1, '{"path":', call_id="ok", name="read"),
                            tool_chunk(0, '"raw-fragment"'),
                            tool_chunk(1, '"a.txt"}'),
                            text_chunk(finish_reason="tool_calls"),
                        ),
                        stream_chunks(tool_chunk(0, '{}', call_id="retry", name="read"),
                                      text_chunk(finish_reason="tool_calls")),
                        stream_chunks(text_chunk("完成", "stop")),
                    )
                else:
                    client, create = make_client(
                        completion(None, "tool_calls", [
                            read_call("bad", '{"private":"raw-fragment"'), read_call("ok", '{"path":"a.txt"}'),
                        ]),
                        completion(None, "tool_calls", [read_call("retry", '{}')]),
                        completion("完成", "stop"),
                    )
                read = AsyncMock(return_value=[{"type": "text", "text": "已读取"}])
                events, calls, results = [], [], []
                api = ExtensionAPI(Path(directory))
                api.on("tool_call", calls.append)
                api.on("tool_result", results.append)
                session = AgentSession(
                    OpenAIChatModel(client, "test-model"), {"read": read}, extensions=api,
                    initial_store=SessionStore.create(path, cwd=Path(directory)),
                )

                history = await session.prompt("读取", on_event=events.append, stream_text=streamed)

                self.assertEqual([entry.kwargs for entry in read.await_args_list], [{"path": "a.txt"}, {}])
                self.assertEqual([event["tool_call_id"] for event in calls], ["ok", "retry"])
                ends = [e for e in events if e["type"] == "tool_execution_end"]
                for observed in (ends, results):
                    self.assertEqual([(e["tool_call_id"], e["is_error"]) for e in observed],
                                     [("bad", True), ("ok", False), ("retry", False)])
                _, assistant, error, success, retry, corrected, final = history
                self.assertEqual(assistant["stop_reason"], "tool_use")
                bad, good = assistant["content"]
                self.assertEqual(bad["arguments"], {})
                self.assertIn("JSON", bad["arguments_error"])
                self.assertEqual(good["arguments"], {"path": "a.txt"})
                self.assertTrue(error["is_error"])
                self.assertFalse(success["is_error"])
                self.assertNotIn("arguments_error", retry["content"][0])
                self.assertFalse(corrected["is_error"])
                self.assertEqual(final["content"][0]["text"], "完成")
                request = create.await_args_list[1].kwargs["messages"]
                self.assertEqual(request[1]["tool_calls"][0], {
                    "id": "bad", "type": "function", "function": {"name": "read", "arguments": "{}"},
                })
                self.assertEqual(request[2:], [
                    {"role": "tool", "tool_call_id": "bad", "content": bad["arguments_error"]},
                    {"role": "tool", "tool_call_id": "ok", "content": "已读取"},
                ])
                self.assertNotIn("raw-fragment", path.read_text(encoding="utf-8"))
                restored = AgentSession(session.model, {}, initial_store=SessionStore.open(path))
                self.assertEqual(restored.messages, history)

    async def test_invalid_arguments_never_become_executable_defaults(self):
        for raw in (None, "", "  ", '{"path":', "null", "[]", '"text"', '{"n":NaN}', '{"n":1e999}'):
            with self.subTest(raw=raw):
                client, _ = make_client(completion(None, "tool_calls", [read_call("bad", raw)]),
                                        completion("请重试", "stop"))
                read = AsyncMock()
                history = await run_agent([], OpenAIChatModel(client, "test-model"), {"read": read})
                read.assert_not_awaited()
                self.assertEqual(history[1]["tool_call_id"], "bad")
                self.assertTrue(history[1]["is_error"])
                self.assertIn("JSON", history[1]["content"][0]["text"])

    async def test_invalid_stream_fragment_cannot_be_skipped_to_form_valid_arguments(self):
        client, _ = make_client(stream_chunks(
            tool_chunk(0, "{", call_id="bad", name="read"),
            tool_chunk(0, {"path": "unexpected"}),
            tool_chunk(0, "}"),
            tool_chunk(1, "{}", call_id="ok", name="read"),
            text_chunk(finish_reason="tool_calls"),
        ), stream_chunks(text_chunk("完成", "stop")))
        read = AsyncMock(return_value=[{"type": "text", "text": "已读取"}])
        history = await run_agent([], OpenAIChatModel(client, "test-model", stream=True),
                                  {"read": read}, tool_execution="parallel")
        read.assert_awaited_once_with()
        self.assertEqual([(r["tool_call_id"], r["is_error"]) for r in history[1:3]],
                         [("bad", True), ("ok", False)])

    async def test_nonstream_length_skips_even_valid_calls_in_same_batch(self):
        client, _ = make_client(
            completion(None, "length", [read_call("ok", "{}"), read_call("cut", '{"path":')]),
            completion("请重试", "stop"),
        )
        read = AsyncMock()
        history = await run_agent([], OpenAIChatModel(client, "test-model"), {"read": read})
        read.assert_not_awaited()
        for block in history[0]["content"]:
            self.assertNotIn("arguments_error", block)
        for result in history[1:3]:
            self.assertTrue(result["is_error"])
            self.assertIn("截断", result["content"][0]["text"])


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
        definition = ADD_DEFINITION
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
            stream_options={"include_usage": True},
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

    async def test_streamed_tool_calls_merge_interleaved_arguments_and_round_trip(self):
        first = stream_chunks(
            text_chunk("Let me add."),
            tool_chunk(0, '{"left":2', call_id="call-a", name="add"),
            tool_chunk(1, '{"left":4', call_id="call-b", name="add"),
            tool_chunk(1, ',"right":5}'),
            tool_chunk(0, ',"right":3}'),
            text_chunk(finish_reason="tool_calls"),
        )
        second = stream_chunks(text_chunk("The results are 5 and 9.", finish_reason="stop"))
        client, create = make_client(first, second)
        adapter = OpenAIChatModel(client, "test-model", tool_definitions=[ADD_DEFINITION], stream=True)
        user = {"role": "user", "content": [{"type": "text", "text": "Add 2 + 3 and 4 + 5."}]}
        executed = []

        async def add(left, right):
            executed.append((left, right))
            return [{"type": "text", "text": str(left + right)}]

        history = await run_agent([user], adapter, {"add": add})

        self.assertEqual(executed, [(2, 3), (4, 5)])
        self.assertEqual(create.await_count, 2)
        first_request, second_request = [entry.kwargs for entry in create.await_args_list]
        self.assertIs(first_request["stream"], True)
        self.assertIs(second_request["stream"], True)
        self.assertEqual(first_request["tools"], [{"type": "function", "function": ADD_DEFINITION}])

        _, wire_assistant, first_result, second_result = second_request["messages"]
        self.assertEqual(wire_assistant["content"], "Let me add.")
        first_call, second_call = wire_assistant["tool_calls"]
        self.assertEqual([first_call["id"], second_call["id"]], ["call-a", "call-b"])
        self.assertEqual(json.loads(first_call["function"]["arguments"]), {"left": 2, "right": 3})
        self.assertEqual(json.loads(second_call["function"]["arguments"]), {"left": 4, "right": 5})
        self.assertEqual(first_result, {"role": "tool", "tool_call_id": "call-a", "content": "5"})
        self.assertEqual(second_result, {"role": "tool", "tool_call_id": "call-b", "content": "9"})
        self.assertEqual(history[1]["stop_reason"], "tool_use")
        self.assertEqual(history[-1], {
            "role": "assistant",
            "content": [{"type": "text", "text": "The results are 5 and 9."}],
            "stop_reason": "stop",
        })

    async def test_truncated_streamed_tool_arguments_are_reported_without_execution(self):
        first = stream_chunks(
            tool_chunk(0, '{"left":2,', call_id="call-cut", name="add"),
            text_chunk(finish_reason="length"),
        )
        second = stream_chunks(text_chunk("Please retry.", finish_reason="stop"))
        client, create = make_client(first, second)
        adapter = OpenAIChatModel(client, "test-model", tool_definitions=[ADD_DEFINITION], stream=True)
        user = {"role": "user", "content": [{"type": "text", "text": "Add 2 + 3."}]}
        add = AsyncMock()

        history = await run_agent([user], adapter, {"add": add})

        add.assert_not_awaited()
        self.assertEqual(len(history), 4)
        self.assertEqual(history[1]["stop_reason"], "length")
        self.assertEqual(history[1]["content"], [
            {"type": "tool_call", "id": "call-cut", "name": "add", "arguments": {}},
        ])
        result = history[2]
        self.assertIs(result["is_error"], True)
        self.assertEqual(result["tool_call_id"], "call-cut")
        self.assertEqual(create.await_count, 2)
        self.assertEqual(create.await_args_list[1].kwargs["messages"][-1], {
            "role": "tool", "tool_call_id": "call-cut", "content": result["content"][0]["text"],
        })
        self.assertEqual(history[-1]["content"], [{"type": "text", "text": "Please retry."}])

    async def test_streamed_tool_call_can_receive_id_before_function(self):
        stream = stream_chunks(
            tool_chunk(0, call_id="call-add"),
            tool_chunk(0, '{"left":2,"right":3}', name="add"),
            text_chunk(finish_reason="tool_calls"),
        )
        client, _ = make_client(stream)
        adapter = OpenAIChatModel(client, "test-model", tool_definitions=[ADD_DEFINITION], stream=True)
        messages = [{"role": "user", "content": [{"type": "text", "text": "Add 2 + 3."}]}]

        reply = await adapter(messages)

        self.assertEqual(reply, {
            "role": "assistant",
            "content": [
                {"type": "tool_call", "id": "call-add", "name": "add", "arguments": {"left": 2, "right": 3}},
            ],
            "stop_reason": "tool_use",
        })

    async def test_records_non_streaming_usage_on_assistant_message(self):
        usage = SimpleNamespace(prompt_tokens=12, completion_tokens=3, total_tokens=15)
        client, _ = make_client(completion("Hello!", "stop", usage=usage))
        adapter = OpenAIChatModel(client, "test-model")
        user = {"role": "user", "content": [{"type": "text", "text": "Say hello."}]}

        history = await run_agent([user], adapter, {})

        self.assertEqual(history, [user, {
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello!"}],
            "stop_reason": "stop",
            "usage": {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
        }])

    async def test_collects_usage_from_stream_chunk_without_choices(self):
        usage = SimpleNamespace(prompt_tokens=20, completion_tokens=5, total_tokens=25)
        stream = stream_chunks(
            text_chunk("The answer"),
            text_chunk(" is 5.", finish_reason="stop"),
            SimpleNamespace(choices=[], usage=usage),
        )
        client, create = make_client(stream)
        adapter = OpenAIChatModel(client, "test-model", stream=True)
        messages = [{"role": "user", "content": [{"type": "text", "text": "What is 2 + 3?"}]}]

        reply = await adapter(messages)

        self.assertEqual(reply, {
            "role": "assistant",
            "content": [{"type": "text", "text": "The answer is 5."}],
            "stop_reason": "stop",
            "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
        })
        self.assertEqual(create.await_args.kwargs["stream_options"], {"include_usage": True})

    async def test_request_failure_returns_terminal_assistant_message(self):
        client, create = make_client(ConnectionError("connection refused"))
        adapter = OpenAIChatModel(client, "test-model")
        user = {"role": "user", "content": [{"type": "text", "text": "Say hello."}]}

        history = await run_agent([user], adapter, {})

        self.assertEqual(create.await_count, 1)
        self.assertEqual(history, [user, {
            "role": "assistant",
            "content": [],
            "stop_reason": "error",
            "error_message": "connection refused",
        }])

    async def test_interrupted_stream_returns_partial_text_and_error(self):
        async def interrupted_stream():
            yield text_chunk("Let me add")
            yield tool_chunk(0, '{"left":2,', call_id="call-cut", name="add")
            raise ConnectionError("stream disconnected")

        client, create = make_client(interrupted_stream())
        adapter = OpenAIChatModel(client, "test-model", tool_definitions=[ADD_DEFINITION], stream=True)
        user = {"role": "user", "content": [{"type": "text", "text": "Add 2 + 3."}]}
        add = AsyncMock()

        history = await run_agent([user], adapter, {"add": add})

        add.assert_not_awaited()
        self.assertEqual(create.await_count, 1)
        self.assertEqual(history, [user, {
            "role": "assistant",
            "content": [{"type": "text", "text": "Let me add"}],
            "stop_reason": "error",
            "error_message": "stream disconnected",
        }])


class OpenAIImageMessageTests(unittest.IsolatedAsyncioTestCase):
    async def test_interleaved_text_and_images_keep_order_and_raw_base64(self):
        client, create = make_client(completion("完成", "stop"))
        adapter = OpenAIChatModel(client, "test-model")
        user = {"role": "user", "content": [
            {"type": "text", "text": "第一张"},
            {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="},
            {"type": "text", "text": "第二张"},
            {"type": "image", "mime_type": "image/jpeg", "data": "/9j/4A=="},
        ]}
        original = json.dumps(user)
        await adapter([user])

        self.assertEqual(create.await_args.kwargs["messages"], [{"role": "user", "content": [
            {"type": "text", "text": "第一张"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            {"type": "text", "text": "第二张"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4A=="}},
        ]}])
        self.assertEqual(json.dumps(user), original)

    async def test_image_only_stream_omits_empty_text(self):
        client, create = make_client(stream_chunks(text_chunk("完成", finish_reason="stop")))
        adapter = OpenAIChatModel(client, "test-model", stream=True)
        await adapter([{"role": "user", "content": [
            {"type": "text", "text": ""},
            {"type": "image", "mime_type": "image/gif", "data": "R0lGODlh"},
        ]}])
        request = create.await_args.kwargs
        self.assertTrue(request["stream"])
        self.assertEqual(request["messages"], [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/gif;base64,R0lGODlh"}},
        ]}])

    async def test_incomplete_image_is_reported_before_sending(self):
        for field in ("mime_type", "data"):
            with self.subTest(field=field):
                client, create = make_client()
                adapter = OpenAIChatModel(client, "test-model")
                image = {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="}
                del image[field]
                reply = await adapter([{"role": "user", "content": [image]}])
                create.assert_not_awaited()
                self.assertEqual(reply["stop_reason"], "error")
                self.assertIn(field, reply["error_message"])


class StreamingEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_stream_ends_the_message_and_propagates(self):
        async def cancelled():
            yield text_chunk("部分内容")
            raise asyncio.CancelledError()

        events = []
        client, _ = make_client(cancelled())
        with self.assertRaises(asyncio.CancelledError):
            await run_agent([], OpenAIChatModel(client, "demo"), {}, on_event=events.append)
        self.assertEqual([e["type"] for e in events], [
            "agent_start", "turn_start", "message_start", "text_delta", "message_update",
            "message_end", "turn_end", "agent_end",
        ])
        self.assertEqual(events[3]["delta"], "部分内容")
        self.assertEqual([e["stop_reason"] for e in events[-3:]], ["aborted"] * 3)

    async def test_output_callback_failure_is_not_a_model_error(self):
        def write(delta):
            raise OSError("输出失败")

        client, _ = make_client(stream_chunks(text_chunk("你好")))
        with self.assertRaisesRegex(OSError, "输出失败"):
            await OpenAIChatModel(client, "demo")([], on_text_delta=write)

    async def test_event_callback_receives_live_text_but_history_has_one_complete_message(self):
        events = []
        snapshots = []

        async def chunks():
            yield text_chunk("你")
            snapshots.append(events.copy())
            yield text_chunk("好", finish_reason="stop")
            usage = SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5)
            yield SimpleNamespace(choices=[], usage=usage)

        client, create = make_client(chunks())
        model = OpenAIChatModel(client, "test-model")
        history = await run_agent([], model, {}, on_event=events.append)

        self.assertTrue(create.await_args.kwargs["stream"])
        self.assertEqual(snapshots, [events[:5]])
        self.assertEqual(snapshots[0][-1], {"type": "message_update", "turn": 1, "characters": 1})
        self.assertEqual([e["delta"] for e in events if e["type"] == "text_delta"], ["你", "好"])
        self.assertEqual([e["type"] for e in events[-3:]], ["message_end", "turn_end", "agent_end"])
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["content"], [{"type": "text", "text": "你好"}])
        self.assertEqual(history[0]["usage"]["total_tokens"], 5)
