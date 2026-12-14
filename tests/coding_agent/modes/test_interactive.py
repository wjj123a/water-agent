import asyncio
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

from water_agent.coding_agent.modes import interactive
from water_agent.coding_agent.modes.events import EventDispatcher
from water_agent.coding_agent.session.session import AgentSession


def reply(*parts):
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": part} for part in parts],
    }


class EventDispatcherTests(unittest.TestCase):
    def test_routes_only_to_the_registered_handler_and_ignores_other_events(self):
        text, tools = [], []
        dispatch = EventDispatcher({
            "text_delta": text.append,
            "tool_execution_start": tools.append,
        })
        delta = {"type": "text_delta", "delta": "你好"}
        start = {"type": "tool_execution_start", "tool_call_id": "read-1", "tool_name": "read"}

        dispatch(delta)
        dispatch(start)
        dispatch({"type": "message_end"})

        self.assertEqual(text, [delta])
        self.assertEqual(tools, [start])


class InteractiveTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_turns_share_history_and_print_only_the_latest_reply(self):
        requests = []
        answers = iter([reply("记住了。"), reply("小明", "。")])

        async def model(history):
            requests.append(deepcopy(history))
            return next(answers)

        session = AgentSession(model, {})
        read = Mock(side_effect=["我叫小明", "我叫什么？", "/exit"])
        outputs = []
        result = await interactive.run_interactive(session, read_line=read, write_line=outputs.append)

        self.assertIsNone(result)
        self.assertEqual(outputs, ["Agent：记住了。", "Agent：小明。"])
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[1], [
            {"role": "user", "content": [{"type": "text", "text": "我叫小明"}]},
            reply("记住了。"),
            {"role": "user", "content": [{"type": "text", "text": "我叫什么？"}]},
        ])
        self.assertEqual(len(session.messages), 4)

    async def test_skips_blank_lines_preserves_text_and_stops_at_eof(self):
        session = AgentSession(AsyncMock(return_value=reply("收到")), {})
        read = Mock(side_effect=["", "   ", "  保留缩进", EOFError()])
        outputs = []
        await interactive.run_interactive(session, read_line=read, write_line=outputs.append)

        self.assertEqual(outputs, ["Agent：收到"])
        self.assertEqual(session.messages[0]["content"][0]["text"], "  保留缩进")

    async def test_exit_before_first_prompt_never_calls_model(self):
        model = AsyncMock()
        outputs = []
        await interactive.run_interactive(
            AgentSession(model, {}), read_line=Mock(side_effect=[" /exit "]), write_line=outputs.append,
        )
        model.assert_not_awaited()
        self.assertEqual(outputs, [])

    async def test_displays_failures_and_accepts_the_next_input(self):
        model = AsyncMock(side_effect=[
            {**reply(), "stop_reason": "error", "error_message": "请求失败"},
            {**reply(), "stop_reason": "aborted", "error_message": "已中止"},
            RuntimeError("连接断开"),
            reply("恢复了"),
        ])
        read = Mock(side_effect=["第一次", "第二次", "第三次", "第四次", "/exit"])
        outputs = []
        await interactive.run_interactive(
            AgentSession(model, {}), read_line=read, write_line=outputs.append,
        )
        self.assertEqual(outputs, ["错误：请求失败", "错误：已中止", "错误：连接断开", "Agent：恢复了"])

    async def test_task_cancellation_propagates_to_session_owner(self):
        session = AgentSession(AsyncMock(side_effect=asyncio.CancelledError()), {})
        read = Mock(side_effect=["你好"])
        with self.assertRaises(asyncio.CancelledError):
            await interactive.run_interactive(session, read_line=read, write_line=self.fail)

    async def test_cancelled_tool_shows_status_before_propagating_cancellation(self):
        outputs = []
        seen_at_start = []

        async def read(path):
            seen_at_start.extend(outputs)
            raise asyncio.CancelledError()

        model = AsyncMock(return_value={"role": "assistant", "content": [{
            "type": "tool_call", "id": "read-1", "name": "read", "arguments": {"path": "note.txt"},
        }]})
        session = AgentSession(model, {"read": read})
        with self.assertRaises(asyncio.CancelledError):
            await interactive.run_interactive(
                session, read_line=Mock(side_effect=["读文件"]), write_line=outputs.append,
            )
        self.assertEqual(seen_at_start, ["[执行中] read"])
        self.assertEqual(outputs, ["[执行中] read", "[已取消] read"])

    async def test_tool_only_message_has_no_empty_agent_prefix(self):
        outputs = []
        call = {"type": "tool_call", "name": "read", "id": "r1", "arguments": {"path": "note.txt"}}

        async def model(history, *, on_text_delta):
            if history[-1]["role"] == "user":
                return {"role": "assistant", "content": [call]}
            on_text_delta("完成")
            return reply("完成")

        read = AsyncMock(return_value=[{"type": "text", "text": "文件正文"}])
        await interactive.run_interactive(
            AgentSession(model, {"read": read}),
            read_line=Mock(side_effect=["读文件", "/exit"]),
            write_line=lambda line: outputs.append(line + "\n"),
            write_chunk=outputs.append,
        )
        self.assertEqual("".join(outputs), "[执行中] read\n[已完成] read\nAgent：完成\n")
