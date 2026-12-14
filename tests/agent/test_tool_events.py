import asyncio
import unittest
from unittest.mock import AsyncMock

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.tools.read import READ_TOOL_DEFINITION


def read_call(call_id="read-1", path="note.txt"):
    return {"type": "tool_call", "id": call_id, "name": "read", "arguments": {"path": path}}


def scripted_model(*calls, stop_reason="tool_use"):
    return AsyncMock(side_effect=[
        {"role": "assistant", "content": list(calls), "stop_reason": stop_reason},
        {"role": "assistant", "content": [{"type": "text", "text": "完成"}]},
    ])


def start(call_id="read-1"):
    return {"type": "tool_execution_start", "tool_call_id": call_id, "tool_name": "read"}


def end(call_id="read-1", *, is_error=False):
    return {"type": "tool_execution_end", "tool_call_id": call_id, "tool_name": "read", "is_error": is_error}


def tool_events(events):
    return [e for e in events if e["type"].startswith("tool_execution_")]


class ToolEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_events_surround_the_call_and_stay_out_of_history(self):
        events = []
        seen_by_tool = []

        async def read(path):
            seen_by_tool.extend(events)
            return [{"type": "text", "text": "蓝色"}]

        history = await run_agent([], scripted_model(read_call()), {"read": read}, on_event=events.append)
        self.assertEqual(seen_by_tool[-2:], [{"type": "message_end", "turn": 1, "stop_reason": "tool_use"}, start()])
        self.assertEqual(events[len(seen_by_tool)], end())
        self.assertEqual([e["turn"] for e in events if e["type"] == "message_end"], [1, 2])
        self.assertEqual([m["role"] for m in history], ["assistant", "tool_result", "assistant"])
        self.assertEqual(history[1]["content"], [{"type": "text", "text": "蓝色"}])
        self.assertFalse(history[1]["is_error"])

    async def test_rejected_or_failed_call_still_has_an_end_event(self):
        for case in ("unregistered", "invalid", "exception", "truncated"):
            with self.subTest(case=case):
                events = []
                read = AsyncMock(side_effect=OSError("读取失败"))
                tools = {} if case == "unregistered" else {"read": read}
                call = read_call(path=42 if case == "invalid" else "note.txt")
                reason = "length" if case == "truncated" else "tool_use"
                history = await run_agent(
                    [], scripted_model(call, stop_reason=reason), tools,
                    tool_definitions=[READ_TOOL_DEFINITION], on_event=events.append,
                )
                self.assertEqual(tool_events(events), [start(), end(is_error=True)])
                self.assertTrue(history[1]["is_error"])
                self.assertEqual(history[1]["tool_call_id"], "read-1")
                self.assertEqual(read.await_count, 1 if case == "exception" else 0)

    async def test_parallel_events_follow_completion_but_history_follows_call_order(self):
        events = []
        second_done = asyncio.Event()

        async def read(path):
            if path == "a.txt":
                await second_done.wait()
            else:
                second_done.set()
            return [{"type": "text", "text": path}]

        model = scripted_model(read_call("a", "a.txt"), read_call("b", "b.txt"))
        async with asyncio.timeout(2):
            history = await run_agent([], model, {"read": read}, tool_execution="parallel", on_event=events.append)
        self.assertEqual(tool_events(events), [start("a"), start("b"), end("b"), end("a")])
        self.assertEqual([m["tool_call_id"] for m in history[1:3]], ["a", "b"])

    async def test_cancellation_ends_the_active_call_and_propagates(self):
        events = []
        read = AsyncMock(side_effect=asyncio.CancelledError())
        with self.assertRaises(asyncio.CancelledError):
            await run_agent([], scripted_model(read_call()), {"read": read}, on_event=events.append)
        self.assertEqual(tool_events(events), [start(), {**end(is_error=True), "cancelled": True}])
        self.assertEqual([e["type"] for e in events[-2:]], ["turn_end", "agent_end"])

    async def test_cancelling_a_batch_only_ends_calls_that_started(self):
        for mode, expected in (("sequential", ["a"]), ("parallel", ["a", "b"])):
            with self.subTest(mode=mode):
                events = []
                ready = asyncio.Event()
                waiting = asyncio.Event()

                async def read(path):
                    if path == expected[-1]:
                        ready.set()
                    await waiting.wait()

                model = scripted_model(read_call("a", "a"), read_call("b", "b"))
                task = asyncio.create_task(run_agent(
                    [], model, {"read": read}, tool_execution=mode, on_event=events.append,
                ))
                try:
                    await asyncio.wait_for(ready.wait(), timeout=2)
                    self.assertEqual(tool_events(events), [start(call_id) for call_id in expected])
                finally:
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                self.assertCountEqual(tool_events(events)[len(expected):], [
                    {**end(call_id, is_error=True), "cancelled": True} for call_id in expected
                ])
                model.assert_awaited_once()
