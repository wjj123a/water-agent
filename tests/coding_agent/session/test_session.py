import unittest
from copy import deepcopy
from unittest.mock import AsyncMock

from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.tools.write import WRITE_TOOL_DEFINITION


def message(role, text):
    return {"role": role, "content": [{"type": "text", "text": text}]}


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_follow_up_receives_previous_turn_once(self):
        user = message("user", "我叫小明")
        answer = message("assistant", "记住了。")
        question = message("user", "我叫什么？")
        final = message("assistant", "小明。")
        requests = []

        async def model(history):
            requests.append(deepcopy(history))
            return answer if len(requests) == 1 else final

        session = AgentSession(model, {})
        self.assertEqual(session.messages, [])
        first = await session.prompt("我叫小明")
        second = await session.prompt("我叫什么？")

        self.assertEqual(requests, [[user], [user, answer, question]])
        self.assertEqual(first, [user, answer])
        self.assertEqual(second, [user, answer, question, final])
        self.assertEqual(session.messages, second)

    async def test_new_session_starts_empty_even_with_same_model(self):
        model = AsyncMock(return_value=message("assistant", "你好"))
        first = AgentSession(model, {})
        second = AgentSession(model, {})
        await first.prompt("我叫小明")
        self.assertEqual(second.messages, [])
        history = await second.prompt("你好")
        self.assertEqual(history, [message("user", "你好"), message("assistant", "你好")])

    async def test_follow_up_keeps_tool_result_without_repeating_call(self):
        call = {"role": "assistant", "content": [{
            "type": "tool_call", "id": "call-1", "name": "add",
            "arguments": {"left": 2, "right": 3},
        }]}
        result = {
            "role": "tool_result", "tool_call_id": "call-1", "tool_name": "add",
            "content": [{"type": "text", "text": "5"}], "is_error": False,
        }
        add = AsyncMock(return_value=result["content"])
        answer = message("assistant", "5")
        final = message("assistant", "10")
        model = AsyncMock(side_effect=[call, answer, final])
        session = AgentSession(model, {"add": add})

        await session.prompt("2 + 3")
        history = await session.prompt("翻倍")

        add.assert_awaited_once_with(left=2, right=3)
        self.assertEqual(history, [
            message("user", "2 + 3"), call, result, answer, message("user", "翻倍"), final,
        ])

    async def test_model_exception_leaves_previous_turn_intact(self):
        answer = message("assistant", "记住了。")
        model = AsyncMock(side_effect=[answer, RuntimeError("断开连接")])
        session = AgentSession(model, {})
        await session.prompt("我叫小明")

        with self.assertRaisesRegex(RuntimeError, "断开连接"):
            await session.prompt("我叫什么？")

        self.assertEqual(session.messages, [message("user", "我叫小明"), answer])

    async def test_system_prompt_once_and_images_only_on_their_turn(self):
        images = [
            {"type": "image", "mime_type": "image/gif", "data": "R0lGODlh"},
            {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="},
        ]
        system = message("system", "简短回答")
        user = message("user", "看图")
        user["content"].extend(deepcopy(images))
        answer = message("assistant", "两张图。")
        question = message("user", "再说一遍")
        final = message("assistant", "两张。")
        requests = []

        async def model(history):
            requests.append(deepcopy(history))
            return answer if len(requests) == 1 else final

        session = AgentSession(model, {}, system_prompt="简短回答")
        self.assertEqual(session.messages, [system])
        await session.prompt("看图", images=images)
        history = await session.prompt("再说一遍")

        self.assertEqual(requests, [[system, user], [system, user, answer, question]])
        self.assertEqual(history, [system, user, answer, question, final])

    async def test_empty_system_prompt_and_images_keep_text_only_history(self):
        answer = message("assistant", "你好")
        model = AsyncMock(return_value=answer)
        session = AgentSession(model, {}, system_prompt="")

        history = await session.prompt("你好", images=[])

        self.assertEqual(history, [message("user", "你好"), answer])

    async def test_follow_up_validates_tool_arguments_before_executing(self):
        def write_call(call_id, arguments):
            return {"role": "assistant", "content": [{
                "type": "tool_call", "id": call_id, "name": "write", "arguments": arguments,
            }]}

        write = AsyncMock(return_value=[{"type": "text", "text": "已写入"}])
        model = AsyncMock(side_effect=[
            message("assistant", "你好"),
            write_call("bad", {"path": "note.txt"}),
            write_call("ok", {"path": "note.txt", "content": "你好"}),
            message("assistant", "完成"),
        ])
        session = AgentSession(model, {"write": write}, tool_definitions=[WRITE_TOOL_DEFINITION])
        await session.prompt("你好")
        history = await session.prompt("把问候写入 note.txt")

        write.assert_awaited_once_with(path="note.txt", content="你好")
        failed, succeeded = [m for m in history if m["role"] == "tool_result"]
        self.assertEqual(failed["tool_call_id"], "bad")
        self.assertTrue(failed["is_error"])
        self.assertIn("write.content", failed["content"][0]["text"])
        self.assertEqual(succeeded["tool_call_id"], "ok")
        self.assertFalse(succeeded["is_error"])
