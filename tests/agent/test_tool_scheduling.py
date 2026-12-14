import asyncio
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from water_agent import ExtensionAPI, create_agent
from water_agent.agent.loop import run_agent
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.tools import edit
from water_agent.coding_agent.tools.registry import create_workspace_tools
from water_agent.coding_agent.tools.write import create_write_tool


def call(name, identity, **arguments):
    return {"type": "tool_call", "name": name, "id": identity, "arguments": arguments}


def batch(*calls):
    return {"role": "assistant", "stop_reason": "tool_use", "content": list(calls)}


def change(old, new):
    return [{"oldText": old, "newText": new}]


FINAL = {"role": "assistant", "stop_reason": "stop", "content": [{"type": "text", "text": "完成"}]}


class ToolSchedulingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.target = self.root / "a.txt"

    async def test_sdk_serial_requirement_applies_only_to_the_batch_using_that_tool(self):
        log, definitions = [], []
        responses = iter([
            batch(call("work", "a", tag="a"), call("publish", "b", tag="b"), call("work", "c", tag="c")),
            batch(call("work", "d", tag="d"), call("work", "e", tag="e")), FINAL,
        ])

        async def model(history):
            return next(responses)

        async def work(tag):
            log.append("start " + tag)
            await asyncio.sleep(0)
            log.append("end " + tag)
            return [{"type": "text", "text": tag}]

        def register(api):
            def provider(name, tools):
                definitions.extend(tools)
                return model

            api.register_provider("local", provider)
            for name, mode in [("work", "parallel"), ("publish", "sequential")]:
                api.register_tool({"name": name, "parameters": {
                    "type": "object", "properties": {"tag": {"type": "string"}}, "required": ["tag"],
                }}, work, execution_mode=mode)

        async with create_agent("local::test", cwd=self.root, persist=False, tool_execution="parallel",
                                extensions=[register], enabled_tools=["work", "publish"]) as agent:
            self.assertTrue((await agent.prompt("执行")).ok)
            self.assertEqual([m["tool_call_id"] for m in agent.messages if m["role"] == "tool_result"],
                             list("abcde"))
        self.assertEqual(log, ["start a", "end a", "start b", "end b", "start c", "end c",
                               "start d", "start e", "end d", "end e"])
        self.assertEqual(len(definitions), 2)
        self.assertNotIn("execution_mode", str(definitions))

    async def test_invalid_modes_rejected_before_registration_or_request(self):
        api = ExtensionAPI(self.root)
        with self.assertRaises(ValueError):
            api.register_tool({"name": "work", "parameters": {"type": "object"}}, AsyncMock(),
                              execution_mode="typo")
        self.assertNotIn("work", api.tools)
        model = AsyncMock(return_value=FINAL)
        with self.assertRaises(ValueError):
            await run_agent([], model, {}, tool_execution="typo")
        model.assert_not_awaited()

    async def test_parallel_edits_read_latest_content_while_another_file_can_finish_first(self):
        self.target.write_text("first second", encoding="utf-8")
        tools, definitions = create_workspace_tools(self.root, ["edit", "write"])
        calls = batch(
            call("edit", "a1", path="a.txt", edits=change("first", "A")),
            call("edit", "a2", path=str(self.target), edits=change("second", "B")),
            call("write", "b", path="b.txt", content="C"),
        )
        loop = asyncio.get_running_loop()
        reading, other_done = asyncio.Event(), asyncio.Event()
        release = threading.Event()
        apply = edit._apply_edits
        reads, order, requests = [], [], []

        def paused(original, edits):
            reads.append(original)
            if edits[0]["oldText"] == "first":
                loop.call_soon_threadsafe(reading.set)
                if not release.wait(5):
                    raise TimeoutError("first edit held too long")
            return apply(original, edits)

        def observe(event):
            if event["type"] == "tool_execution_end":
                order.append(event["tool_call_id"])
                if event["tool_call_id"] == "b":
                    other_done.set()

        async def model(messages):
            requests.append(messages.copy())
            return calls if len(requests) == 1 else FINAL

        with patch.object(edit, "_apply_edits", paused):
            task = asyncio.create_task(run_agent([], model, tools, tool_execution="parallel",
                                                 tool_definitions=definitions, on_event=observe, stream_text=False))
            try:
                await asyncio.wait_for(asyncio.gather(reading.wait(), other_done.wait()), 3)
                self.assertEqual((self.root / "b.txt").read_bytes(), b"C")
                self.assertEqual(reads, ["first second"])
            finally:
                release.set()
                history = await task
        self.assertEqual(reads, ["first second", "A second"])
        self.assertEqual(self.target.read_bytes(), b"A B")
        self.assertEqual(order, ["b", "a1", "a2"])
        self.assertEqual([m["tool_call_id"] for m in requests[1][1:]], ["a1", "a2", "b"])
        self.assertTrue(all(not m["is_error"] for m in history[1:4]))

    async def test_write_and_edit_share_queue_even_for_a_new_path_and_separate_factories(self):
        write = create_write_tool(self.root)
        replace = edit.create_edit_tool(self.root)
        async with asyncio.timeout(4):
            await asyncio.gather(
                write("sub/file.txt", "before"),
                replace(str(self.root / "sub" / "file.txt"), change("before", "after")),
            )
        self.assertEqual((self.root / "sub" / "file.txt").read_bytes(), b"after")

    async def test_failed_edit_releases_path_before_next_edit(self):
        self.target.write_bytes(b"before")
        replace = edit.create_edit_tool(self.root)
        async with asyncio.timeout(3):
            failed, success = await asyncio.gather(
                replace("a.txt", change("missing", "wrong")),
                replace("./a.txt", change("before", "after")), return_exceptions=True,
            )
        self.assertIsInstance(failed, ValueError)
        self.assertIsInstance(success, list)
        self.assertEqual(self.target.read_bytes(), b"after")

    async def test_cancelled_waiter_never_writes_and_running_thread_keeps_lock_until_exit(self):
        from water_agent.coding_agent.tools.file_mutation import mutate_file

        loop = asyncio.get_running_loop()
        started, release = asyncio.Event(), threading.Event()
        order = []

        def blocked(target):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(5):
                raise TimeoutError("worker held too long")
            order.append("first")
            target.write_bytes(b"first")

        first = asyncio.create_task(mutate_file(self.target, blocked))
        try:
            await asyncio.wait_for(started.wait(), 2)
            waiting = asyncio.create_task(mutate_file(self.target, lambda _: order.append("cancelled")))
            await asyncio.sleep(0)
            waiting.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiting
            first.cancel()
            await asyncio.sleep(0)
            self.assertFalse(first.done())
            last = asyncio.create_task(create_write_tool(self.root)("a.txt", "last"))
            await asyncio.sleep(0)
            self.assertFalse(last.done())
        finally:
            release.set()
            await asyncio.gather(first, return_exceptions=True)
        self.assertTrue(first.cancelled())
        await asyncio.wait_for(last, 2)
        self.assertEqual(order, ["first"])
        self.assertEqual(self.target.read_bytes(), b"last")

    async def test_cancelled_batch_distinguishes_active_edit_from_queued_write(self):
        self.target.write_bytes(b"first")
        tools, definitions = create_workspace_tools(self.root, ["edit", "write"])
        tools["done"] = AsyncMock(return_value=[])
        model = AsyncMock(return_value=batch(
            call("done", "done"), call("edit", "edit", path="a.txt", edits=change("first", "second")),
            call("write", "waiting", path="./a.txt", content="should not be written"),
        ))
        loop = asyncio.get_running_loop()
        reading, release = asyncio.Event(), threading.Event()
        apply = edit._apply_edits

        def paused(original, edits):
            loop.call_soon_threadsafe(reading.set)
            if not release.wait(5):
                raise TimeoutError("edit held too long")
            return apply(original, edits)

        session = AgentSession(model, tools, tool_definitions=definitions, tool_execution="parallel")
        with patch.object(edit, "_apply_edits", paused):
            task = asyncio.create_task(session.prompt("修改文件"))
            try:
                await asyncio.wait_for(reading.wait(), 2)
                task.cancel()
                await asyncio.sleep(0)
            finally:
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
        self.assertEqual([r.get("status") for r in session.messages[2:]], [None, "unknown", "skipped"])
        self.assertEqual(self.target.read_bytes(), b"second")
        model.assert_awaited_once()
