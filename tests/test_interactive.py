import asyncio
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

from water_agent.agent_session import AgentSession
from water_agent.modes import interactive


def reply(*parts):
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": part} for part in parts],
    }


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
