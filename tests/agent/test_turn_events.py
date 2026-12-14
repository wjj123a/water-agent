import asyncio
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.compaction import ContextBudget, ContextBudgetExceeded
from water_agent.coding_agent.extensions import ExtensionAPI
from water_agent.coding_agent.session.session import AgentSession


def reply(value="蓝色", reason="stop"):
    return {"role": "assistant", "content": [{"type": "text", "text": value}], "stop_reason": reason}


CALL = {"role": "assistant", "stop_reason": "tool_use", "content": [
    {"type": "tool_call", "id": "r", "name": "read", "arguments": {"path": "private.txt"}},
]}


def kinds(events):
    return [e["type"] for e in events]


class TurnEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_standalone_stream_reports_cumulative_progress_and_one_answer(self):
        events = []

        async def model(messages, *, on_text_delta):
            on_text_delta("蓝")
            self.assertEqual(events[-1], {"type": "message_update", "turn": 1, "characters": 1})
            on_text_delta("色")
            return reply()

        history = await run_agent([], model, {}, on_event=events.append)
        self.assertEqual(history, [reply()])
        self.assertEqual(events, [
            {"type": "agent_start"}, {"type": "turn_start", "turn": 1},
            {"type": "message_start", "turn": 1},
            {"type": "text_delta", "delta": "蓝"}, {"type": "message_update", "turn": 1, "characters": 1},
            {"type": "text_delta", "delta": "色"}, {"type": "message_update", "turn": 1, "characters": 2},
            {"type": "message_end", "turn": 1, "stop_reason": "stop"},
            {"type": "turn_end", "turn": 1, "stop_reason": "stop"},
            {"type": "agent_end", "ok": True, "stop_reason": "stop", "text": "蓝色"},
        ])

    async def test_tools_finish_inside_first_turn_and_extensions_observe_same_sequence(self):
        events, observed = [], []
        expected = ["agent_start", "turn_start", "message_start", "message_update", "message_end",
                    "tool_execution_start", "tool_execution_end", "turn_end", "turn_start",
                    "message_start", "message_update", "message_end", "turn_end", "agent_end"]
        api = ExtensionAPI(Path.cwd())
        for name in set(expected):
            api.on(name, observed.append)
        read = AsyncMock(side_effect=OSError("私有诊断"))
        session = AgentSession(AsyncMock(side_effect=[CALL, reply()]), {"read": read}, extensions=api)
        history = await session.prompt("读文件", on_event=events.append, stream_text=False)
        self.assertEqual(kinds(events), expected)
        self.assertEqual(observed, events)
        self.assertEqual([e["turn"] for e in events if e["type"] == "turn_end"], [1, 2])
        self.assertEqual([e["stop_reason"] for e in events if e["type"] == "turn_end"], ["tool_use", "stop"])
        self.assertTrue(history[2]["is_error"])
        self.assertTrue(events[-1]["ok"])
        self.assertNotIn("private.txt", str(events))
        self.assertNotIn("私有诊断", str(events))

    async def test_steering_and_follow_up_are_turns_and_next_prompt_restarts_numbering(self):
        events = []

        async def model(messages):
            if len(messages) == 1:
                session.steer("引导")
                session.follow_up("追问")
            return reply()

        session = AgentSession(model, {})
        for prompt in ("任务一", "任务二"):
            await session.prompt(prompt, on_event=events.append, stream_text=False)
        for phase in ("start", "end"):
            self.assertEqual(kinds(events).count("agent_" + phase), 2)
            self.assertEqual([e["turn"] for e in events if e["type"] == "turn_" + phase], [1, 2, 3, 1])

    async def test_returned_failure_raised_error_and_cancellation_close_once(self):
        for failure, reason in [(reply("片段", "error"), "error"), (reply("", "aborted"), "aborted"),
                                (ValueError("内部异常"), "error"), (asyncio.CancelledError(), "aborted")]:
            with self.subTest(reason=reason, failure=failure):
                events = []

                async def model(messages, *, on_text_delta):
                    on_text_delta("片段")
                    if isinstance(failure, BaseException):
                        raise failure
                    return failure

                session = AgentSession(model, {})
                if isinstance(failure, BaseException):
                    with self.assertRaises(type(failure)):
                        await session.prompt("任务", on_event=events.append)
                else:
                    await session.prompt("任务", on_event=events.append)
                self.assertEqual(kinds(events), ["agent_start", "turn_start", "message_start",
                                                "text_delta", "message_update", "message_end", "turn_end", "agent_end"])
                self.assertEqual([e["stop_reason"] for e in events[-3:]], [reason] * 3)
                self.assertFalse(events[-1]["ok"])

    async def test_cancel_during_tool_does_not_end_message_twice(self):
        events = []
        session = AgentSession(AsyncMock(return_value=CALL), {"read": AsyncMock(side_effect=asyncio.CancelledError())})
        with self.assertRaises(asyncio.CancelledError):
            await session.prompt("读文件", on_event=events.append)
        self.assertEqual(kinds(events), ["agent_start", "turn_start", "message_start", "message_update",
                                        "message_end", "tool_execution_start", "tool_execution_end", "turn_end", "agent_end"])
        self.assertEqual(events[4]["stop_reason"], "tool_use")
        self.assertEqual([e["stop_reason"] for e in events[-2:]], ["aborted", "aborted"])

    async def test_budget_rejection_precedes_turn_and_save_failure_ends_only_task(self):
        events = []
        model = AsyncMock(return_value=reply())
        session = AgentSession(model, {}, context_budget=ContextBudget(2))
        with self.assertRaises(ContextBudgetExceeded):
            await session.prompt("超过预算" * 100, on_event=events.append)
        model.assert_not_awaited()
        self.assertEqual(kinds(events), ["agent_start", "agent_end"])
        self.assertFalse(events[-1]["ok"])
        events.clear()
        session = AgentSession(model, {}, store_factory=Mock(side_effect=OSError("磁盘已满")))
        with self.assertRaises(OSError):
            await session.prompt("任务", on_event=events.append, stream_text=False)
        self.assertEqual(kinds(events)[-3:], ["message_end", "turn_end", "agent_end"])
        self.assertEqual([e["stop_reason"] for e in events[-3:]], ["stop", "stop", "error"])
        self.assertEqual(kinds(events).count("agent_end"), 1)
