import asyncio
import unittest
from collections import deque
from copy import deepcopy

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.tools.edit import EDIT_TOOL_DEFINITION
from water_agent.coding_agent.tools.write import WRITE_TOOL_DEFINITION


class ScriptedModel:
    def __init__(self, *replies):
        self.replies = deque(replies)
        self.requests = []

    async def __call__(self, messages):
        self.requests.append(deepcopy(messages))
        if not self.replies:
            raise AssertionError("The agent requested an extra model reply")
        return self.replies.popleft()


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_checkpoint_only_after_each_complete_batch_in_call_order(self):
        user = {"role": "user", "content": [{"type": "text", "text": "读取"}]}

        def batch(*ids):
            return {"role": "assistant", "content": [
                {"type": "tool_call", "id": i, "name": "read", "arguments": {"path": i}} for i in ids
            ]}

        for mode in ("sequential", "parallel"):
            with self.subTest(mode=mode):
                snapshots = []
                model = ScriptedModel(batch("a", "b"), batch("c"), {"role": "assistant", "content": []})

                async def read(path):
                    if path == "b":
                        raise ValueError("读失败")
                    return [{"type": "text", "text": path}]

                def checkpoint(history):
                    self.assertEqual(len(model.requests), len(snapshots) + 1)
                    snapshots.append(history)

                history = await run_agent([user], model, {"read": read}, tool_execution=mode,
                                          on_tool_batch_completed=checkpoint)
                self.assertEqual(snapshots, [history[:4], history[:6]])
                self.assertEqual([row["tool_call_id"] for row in snapshots[0][2:]], ["a", "b"])
                self.assertTrue(snapshots[0][-1]["is_error"])
                self.assertEqual(model.requests[1:], snapshots)

    async def test_stops_after_a_text_reply(self):
        user = {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
        final = {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]}
        model = ScriptedModel(final)

        history = await run_agent([user], model, {})

        self.assertEqual(model.requests, [[user]])
        self.assertEqual(history, [user, final])

    async def test_executes_a_tool_and_sends_its_result_to_the_model(self):
        user = {"role": "user", "content": [{"type": "text", "text": "What is 2 + 3?"}]}
        assistant = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me calculate that."},
                {
                    "type": "tool_call",
                    "id": "call-1",
                    "name": "add",
                    "arguments": {"left": 2, "right": 3},
                },
            ],
        }
        final = {"role": "assistant", "content": [{"type": "text", "text": "The result is 5."}]}
        model = ScriptedModel(assistant, final)
        tool_arguments = []

        async def add(left, right):
            tool_arguments.append((left, right))
            return [{"type": "text", "text": str(left + right)}]

        initial_history = [user]
        history = await run_agent(initial_history, model, {"add": add})

        result = {
            "role": "tool_result",
            "tool_call_id": "call-1",
            "tool_name": "add",
            "content": [{"type": "text", "text": "5"}],
            "is_error": False,
        }
        self.assertEqual(tool_arguments, [(2, 3)])
        self.assertEqual(model.requests, [[user], [user, assistant, result]])
        self.assertEqual(history, [user, assistant, result, final])
        self.assertEqual(initial_history, [user])

    async def test_reports_missing_tool_arguments(self):
        await self.assert_failed_divide_is_reported({"left": 6}, "right")

    async def test_reports_tool_execution_failure(self):
        await self.assert_failed_divide_is_reported({"left": 6, "right": 0}, "division by zero")

    async def assert_failed_divide_is_reported(self, arguments, expected_reason):
        async def divide(left, right):
            return [{"type": "text", "text": str(left / right)}]

        user = {"role": "user", "content": [{"type": "text", "text": "Please divide."}]}
        assistant = {
            "role": "assistant",
            "content": [
                {"type": "tool_call", "id": "call-3", "name": "divide", "arguments": arguments},
            ],
        }
        final = {"role": "assistant", "content": [{"type": "text", "text": "I could not divide."}]}
        model = ScriptedModel(assistant, final)

        history = await run_agent([user], model, {"divide": divide})

        self.assertEqual(len(history), 4)
        result = history[2]
        self.assertEqual(result["role"], "tool_result")
        self.assertEqual(result["tool_call_id"], "call-3")
        self.assertEqual(result["tool_name"], "divide")
        self.assertIs(result["is_error"], True)
        self.assertEqual(result["content"][0]["type"], "text")
        self.assertIn(expected_reason, result["content"][0]["text"])
        self.assertEqual(model.requests, [[user], [user, assistant, result]])
        self.assertEqual(history, [user, assistant, result, final])

    async def test_sends_an_error_result_for_an_unregistered_tool(self):
        user = {"role": "user", "content": [{"type": "text", "text": "Check the file."}]}
        assistant = {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_call",
                    "id": "call-2",
                    "name": "read",
                    "arguments": {"path": "note.txt"},
                },
            ],
        }
        final = {"role": "assistant", "content": [{"type": "text", "text": "I could not read it."}]}
        model = ScriptedModel(assistant, final)

        history = await run_agent([user], model, {})

        self.assertEqual(len(history), 4)
        result = history[2]
        self.assertEqual(result["role"], "tool_result")
        self.assertEqual(result["tool_call_id"], "call-2")
        self.assertEqual(result["tool_name"], "read")
        self.assertIs(result["is_error"], True)
        self.assertEqual(result["content"][0]["type"], "text")
        self.assertTrue(result["content"][0]["text"].strip())
        self.assertEqual(model.requests, [[user], [user, assistant, result]])
        self.assertEqual(history, [user, assistant, result, final])

    async def test_runs_multiple_tool_calls_sequentially_by_default(self):
        events = []

        async def echo(value):
            events.append(("start", value))
            await asyncio.sleep(0)
            events.append(("finish", value))
            return [{"type": "text", "text": value}]

        await self.assert_tool_batch_reaches_model(echo)

        self.assertEqual(events, [
            ("start", "first"), ("finish", "first"),
            ("start", "second"), ("finish", "second"),
        ])

    async def test_runs_tools_in_parallel_and_reports_results_in_call_order(self):
        second_finished = asyncio.Event()
        completed = []

        async def echo(value):
            if value == "first":
                await second_finished.wait()
            completed.append(value)
            if value == "second":
                second_finished.set()
            return [{"type": "text", "text": value}]

        await self.assert_tool_batch_reaches_model(echo, tool_execution="parallel")

        self.assertEqual(completed, ["second", "first"])

    async def test_reports_truncated_tool_calls_without_executing_them(self):
        user = {"role": "user", "content": [{"type": "text", "text": "Echo both values."}]}
        assistant = {
            "role": "assistant",
            "stop_reason": "length",
            "content": [
                {"type": "tool_call", "id": "call-a", "name": "echo", "arguments": {"value": "first"}},
                {"type": "tool_call", "id": "call-b", "name": "echo", "arguments": {"value": "second"}},
            ],
        }
        final = {"role": "assistant", "content": [{"type": "text", "text": "Please retry."}]}
        executed = []

        async def echo(value):
            executed.append(value)
            return [{"type": "text", "text": value}]

        for mode in ("sequential", "parallel"):
            with self.subTest(tool_execution=mode):
                executed.clear()
                model = ScriptedModel(assistant, final)
                history = await run_agent([user], model, {"echo": echo}, tool_execution=mode)

                self.assertEqual(executed, [])
                self.assertEqual(len(history), 5)
                results = history[2:4]
                self.assertEqual([result["tool_call_id"] for result in results], ["call-a", "call-b"])
                for result in results:
                    self.assertEqual(result["role"], "tool_result")
                    self.assertEqual(result["tool_name"], "echo")
                    self.assertIs(result["is_error"], True)
                    self.assertEqual(result["content"][0]["type"], "text")
                    self.assertTrue(result["content"][0]["text"].strip())
                self.assertEqual(model.requests, [[user], [user, assistant, *results]])
                self.assertEqual(history, [user, assistant, *results, final])

    async def test_stops_after_a_model_error_or_abort(self):
        user = {"role": "user", "content": [{"type": "text", "text": "Echo the value."}]}
        call = {"type": "tool_call", "id": "call-stop", "name": "echo", "arguments": {"value": "hello"}}
        executed = []

        async def echo(value):
            executed.append(value)
            return [{"type": "text", "text": value}]

        for reason in ("error", "aborted"):
            with self.subTest(stop_reason=reason):
                executed.clear()
                assistant = {"role": "assistant", "stop_reason": reason, "content": [call]}
                extra_reply = {"role": "assistant", "content": [{"type": "text", "text": "Extra reply."}]}
                model = ScriptedModel(assistant, extra_reply)

                history = await run_agent([user], model, {"echo": echo})

                self.assertEqual(executed, [])
                self.assertEqual(model.requests, [[user]])
                self.assertEqual(history, [user, assistant])

    async def test_cancelling_the_run_stops_the_model_request(self):
        user = {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
        started = asyncio.Event()
        release = asyncio.Event()
        stopped = asyncio.Event()
        requests = []

        async def model(messages):
            requests.append(list(messages))
            started.set()
            try:
                await release.wait()
                return {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]}
            finally:
                stopped.set()

        await self.assert_run_can_be_cancelled(run_agent([user], model, {}), started, release)

        self.assertTrue(stopped.is_set())
        self.assertEqual(requests, [[user]])

    async def test_cancelling_the_run_stops_active_tools(self):
        user = {"role": "user", "content": [{"type": "text", "text": "Wait for both values."}]}
        calls = [
            {"type": "tool_call", "id": "call-a", "name": "wait", "arguments": {"value": "first"}},
            {"type": "tool_call", "id": "call-b", "name": "wait", "arguments": {"value": "second"}},
        ]
        assistant = {"role": "assistant", "content": calls}

        for mode, expected in (("sequential", ["first"]), ("parallel", ["first", "second"])):
            with self.subTest(tool_execution=mode):
                started = asyncio.Event()
                release = asyncio.Event()
                running = []
                stopped = []

                async def wait(value):
                    running.append(value)
                    if len(running) == len(expected):
                        started.set()
                    try:
                        await release.wait()
                        return [{"type": "text", "text": value}]
                    finally:
                        stopped.append(value)

                model = ScriptedModel(assistant)
                execution = run_agent([user], model, {"wait": wait}, tool_execution=mode)
                await self.assert_run_can_be_cancelled(execution, started, release)

                self.assertCountEqual(running, expected)
                self.assertCountEqual(stopped, expected)
                self.assertEqual(model.requests, [[user]])

    async def assert_run_can_be_cancelled(self, execution, started, release):
        task = asyncio.create_task(execution)
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=2)
            self.assertIn(task, done, "Agent did not stop after cancellation")
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def assert_tool_batch_reaches_model(self, echo, **options):
        user = {"role": "user", "content": [{"type": "text", "text": "Echo both values."}]}
        calls = [
            {"type": "tool_call", "id": "call-a", "name": "echo", "arguments": {"value": "first"}},
            {"type": "tool_call", "id": "call-b", "name": "echo", "arguments": {"value": "second"}},
        ]
        assistant = {"role": "assistant", "content": calls}
        final = {"role": "assistant", "content": [{"type": "text", "text": "Both values echoed."}]}
        model = ScriptedModel(assistant, final)

        history = await asyncio.wait_for(run_agent([user], model, {"echo": echo}, **options), timeout=2)

        results = [
            {
                "role": "tool_result",
                "tool_call_id": call["id"],
                "tool_name": "echo",
                "content": [{"type": "text", "text": call["arguments"]["value"]}],
                "is_error": False,
            }
            for call in calls
        ]
        self.assertEqual(model.requests, [[user], [user, assistant, *results]])
        self.assertEqual(history, [user, assistant, *results, final])


class AgentToolValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_call_is_skipped_without_blocking_valid_sibling(self):
        user = {"role": "user", "content": [{"type": "text", "text": "写入文件。"}]}
        assistant = {"role": "assistant", "content": [
            {"type": "tool_call", "id": "call-bad", "name": "write",
             "arguments": {"path": "note.txt", "content": 42}},
            {"type": "tool_call", "id": "call-good", "name": "write",
             "arguments": {"path": "note.txt", "content": "你好"}},
        ]}
        final = {"role": "assistant", "content": [{"type": "text", "text": "已处理。"}]}

        for mode in ("sequential", "parallel"):
            with self.subTest(mode=mode):
                writes = []

                async def write(path, content):
                    writes.append((path, content))
                    return [{"type": "text", "text": "ok"}]

                model = ScriptedModel(assistant, final)
                history = await run_agent(
                    [user], model, {"write": write},
                    tool_execution=mode, tool_definitions=[WRITE_TOOL_DEFINITION],
                )

                self.assertEqual(writes, [("note.txt", "你好")])
                bad, good = history[2:4]
                self.assertEqual(bad["tool_call_id"], "call-bad")
                self.assertTrue(bad["is_error"])
                for part in ("write", "content", "string"):
                    self.assertIn(part, bad["content"][0]["text"])
                self.assertEqual(good["tool_call_id"], "call-good")
                self.assertFalse(good["is_error"])
                self.assertEqual(good["content"], [{"type": "text", "text": "ok"}])
                self.assertEqual(model.requests, [[user], [user, assistant, bad, good]])

    async def test_tool_receives_validated_copy_of_nested_arguments(self):
        user = {"role": "user", "content": [{"type": "text", "text": "修改文件。"}]}
        call = {
            "type": "tool_call", "id": "call-edit", "name": "edit",
            "arguments": {"path": "note.txt", "edits": [{"oldText": "草稿", "newText": "完成"}]},
        }
        assistant = {"role": "assistant", "content": [call]}
        original = deepcopy(assistant)
        model = ScriptedModel(assistant, {"role": "assistant", "content": [{"type": "text", "text": "完成。"}]})

        async def edit(path, edits):
            edits.clear()
            return [{"type": "text", "text": "ok"}]

        history = await run_agent([user], model, {"edit": edit}, tool_definitions=[EDIT_TOOL_DEFINITION])

        self.assertFalse(history[2]["is_error"])
        self.assertEqual(history[1], original)
        self.assertEqual(model.requests[1][1], original)

    async def test_nested_error_reaches_model_before_edit_runs(self):
        user = {"role": "user", "content": [{"type": "text", "text": "修改文件。"}]}
        call = {
            "type": "tool_call", "id": "call-edit", "name": "edit",
            "arguments": {"path": "note.txt", "edits": [
                {"oldText": "草稿", "newText": "完成"},
                {"oldText": "", "newText": ""},
            ]},
        }
        assistant = {"role": "assistant", "content": [call]}
        final = {"role": "assistant", "content": [{"type": "text", "text": "第二项缺少原文。"}]}
        model = ScriptedModel(assistant, final)
        calls = []

        async def edit(path, edits):
            calls.append((path, edits))
            return [{"type": "text", "text": "ok"}]

        history = await run_agent([user], model, {"edit": edit}, tool_definitions=[EDIT_TOOL_DEFINITION])

        self.assertEqual(calls, [])
        result = history[2]
        self.assertEqual(result["tool_call_id"], "call-edit")
        self.assertTrue(result["is_error"])
        self.assertIn("edit.edits.1.oldText", result["content"][0]["text"])
        self.assertIn("minLength", result["content"][0]["text"])
        self.assertEqual(model.requests, [[user], [user, assistant, result]])
