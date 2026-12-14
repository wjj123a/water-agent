import asyncio
import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.main import main
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.tools.read import READ_TOOL_DEFINITION


def message(role, text):
    return {"role": role, "content": [{"type": "text", "text": text}]}


class ResetSessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_reset_discards_images_and_tool_history_but_preserves_configuration(self):
        call = {"role": "assistant", "content": [{
            "type": "tool_call", "id": "read-1", "name": "read", "arguments": {"path": "note.txt"},
        }]}
        model = AsyncMock(side_effect=[call, message("assistant", "已读")])
        tools = {"read": AsyncMock(return_value=[{"type": "text", "text": "旧内容"}])}
        definitions = [READ_TOOL_DEFINITION]
        session = AgentSession(model, tools, system_prompt="简短回答", tool_definitions=definitions)
        image = {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="}
        previous = await session.prompt("看图并读文件", images=[image])

        self.assertIsNone(session.reset())
        session.reset()
        self.assertEqual(session.messages, [message("system", "简短回答")])
        self.assertEqual(len(previous), 5)
        self.assertEqual(previous[1]["content"][1], image)
        self.assertEqual(previous[3]["tool_call_id"], "read-1")
        self.assertIs(session.model, model)
        self.assertEqual(session.tools, tools)
        self.assertEqual(session.tool_definitions, definitions)
        self.assertEqual(model.await_count, 2)

    async def test_without_system_prompt_reset_leaves_empty_history(self):
        session = AgentSession(AsyncMock(return_value=message("assistant", "你好")), {})
        await session.prompt("你好")
        session.reset()
        session.reset()
        self.assertEqual(session.messages, [])

    async def test_active_prompt_rejects_reset_and_cancellation_releases_it(self):
        started = asyncio.Event()

        async def model(history):
            started.set()
            await asyncio.Event().wait()

        session = AgentSession(model, {}, system_prompt="简短回答")
        task = asyncio.create_task(session.prompt("等待"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            with self.assertRaises(RuntimeError):
                session.reset()
            with self.assertRaises(RuntimeError):
                await asyncio.wait_for(session.prompt("重复提交"), timeout=2)
            with self.assertRaises(RuntimeError):
                session.reset()
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        session.reset()
        self.assertEqual(session.messages, [message("system", "简短回答")])

    async def test_model_exception_does_not_block_reset(self):
        model = AsyncMock(side_effect=[message("assistant", "你好"), RuntimeError("连接失败")])
        session = AgentSession(model, {})
        await session.prompt("你好")
        with self.assertRaisesRegex(RuntimeError, "连接失败"):
            await session.prompt("再问一次")
        session.reset()
        self.assertEqual(session.messages, [])


class NewSessionCliTests(unittest.TestCase):
    def invoke(self, lines, responses, *options):
        create = AsyncMock(side_effect=responses)
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock(),
        )
        factory = Mock(return_value=client)
        output = io.StringIO()
        with (
            TemporaryDirectory() as cwd,
            patch.object(Path, "home", return_value=Path(cwd)),
            patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}),
            patch.object(sys, "stdin", io.StringIO(lines)),
            redirect_stdout(output),
        ):
            code = main([
                "--interactive", "--model", "demo", "--cwd", cwd, "--no-tools", "-nc", *options,
            ], client_factory=factory)

        self.assertEqual(code, 0)
        factory.assert_called_once()
        client.close.assert_awaited_once()
        return output.getvalue(), [call.kwargs["messages"] for call in create.await_args_list]

    def test_streaming_reset_is_local_and_only_matches_the_exact_command(self):
        async def stream(text):
            delta = SimpleNamespace(content=text, tool_calls=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")])

        output, requests = self.invoke(
            "你好\n/new\n/new 是什么意思？\n/exit\n",
            [stream("第一次回答"), stream("第二次回答")],
        )
        self.assertEqual(output, "你：Agent：第一次回答\n你：已开始新会话。\n你：Agent：第二次回答\n你：")
        self.assertEqual(requests, [
            [{"role": "user", "content": "你好"}],
            [{"role": "user", "content": "/new 是什么意思？"}],
        ])

    def test_new_is_local_and_next_request_keeps_only_the_system_prompt(self):
        def response(text):
            reply = SimpleNamespace(content=text, tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=reply, finish_reason="stop")])

        output, (first, second) = self.invoke(
            "我叫小明\n /new \n我叫什么？\n/exit\n",
            [response("记住了。"), response("请告诉我你的名字。")],
            "--no-stream", "--system-prompt", "简短回答",
        )
        self.assertEqual(output.count("已开始新会话。"), 1)
        self.assertEqual(first[-1], {"role": "user", "content": "我叫小明"})
        self.assertEqual(second, [
            {"role": "system", "content": "简短回答"},
            {"role": "user", "content": "我叫什么？"},
        ])
