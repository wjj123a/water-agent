import asyncio
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.core.app import create_session
from water_agent.coding_agent.main import main


def response(text):
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


def client_factory(create):
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        close=AsyncMock(),
    )
    return Mock(return_value=client)


class ModelSwitchCliTests(unittest.TestCase):
    def invoke(self, lines, *responses, options=()):
        create = AsyncMock(side_effect=responses)
        factory = client_factory(create)
        output = io.StringIO()
        with (
            TemporaryDirectory() as directory,
            patch.object(Path, "home", return_value=Path(directory)),
            patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}),
            patch.object(sys, "stdin", io.StringIO(lines)),
            redirect_stdout(output),
        ):
            settings = Path(directory) / ".water_agent" / "settings.json"
            settings.parent.mkdir()
            original = json.dumps({"model_name": "small", "model_inputs": {"large": ["text"]}})
            settings.write_text(original, encoding="utf-8")
            status = main([
                "--interactive", "--cwd", directory, "--tools", "read",
                "--system-prompt", "简短回答", "-nc", *options,
            ], client_factory=factory)
            self.assertEqual(settings.read_text(encoding="utf-8"), original)

        self.assertEqual(status, 0)
        factory.assert_called_once()
        factory.return_value.close.assert_awaited_once()
        return output.getvalue(), [call.kwargs for call in create.await_args_list]

    def test_switch_keeps_history_and_tools_and_new_keeps_selection(self):
        output, requests = self.invoke(
            "/model\n我叫小明\n/model large\n我叫什么？\n/new\n/model\n你好\n/exit\n",
            response("记住了。"), response("小明。"), response("你好。"), options=("--no-stream",),
        )
        self.assertIn("当前模型：small", output)
        self.assertIn("已切换模型：large", output)
        self.assertIn("当前模型：large", output)
        self.assertEqual([r["model"] for r in requests], ["small", "large", "large"])
        first, second, third = requests
        self.assertEqual([t["function"]["name"] for t in first["tools"]], ["read"])
        self.assertEqual(second["tools"], first["tools"])
        self.assertEqual(second["messages"], [
            {"role": "system", "content": "简短回答"},
            {"role": "user", "content": "我叫小明"},
            {"role": "assistant", "content": "记住了。"},
            {"role": "user", "content": "我叫什么？"},
        ])
        self.assertEqual(third["messages"], [first["messages"][0], {"role": "user", "content": "你好"}])

    def test_unknown_model_keeps_selection_and_similar_prefix_is_normal_text(self):
        output, requests = self.invoke(
            "/model missing\n/model\n/models 是什么？\n/exit\n", response("回答"), options=("--no-stream",),
        )
        self.assertIn("missing", output)
        self.assertIn("当前模型：small", output)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["model"], "small")
        self.assertEqual(requests[0]["messages"][-1]["content"], "/models 是什么？")

    def test_streaming_switch_can_return_to_unlisted_startup_model(self):
        async def stream(text):
            delta = SimpleNamespace(content=text, tool_calls=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")])

        output, requests = self.invoke(
            "/model large\n第一问\n/model small\n第二问\n/exit\n", stream("甲"), stream("乙"),
        )
        self.assertEqual([r["model"] for r in requests], ["large", "small"])
        self.assertTrue(all(r["stream"] for r in requests))
        self.assertEqual(output.count("Agent：甲"), 1)
        self.assertEqual(output.count("Agent：乙"), 1)


class ModelSwitchSessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}))
        self.create = AsyncMock(return_value=response("完成"))
        self.factory = client_factory(self.create)

    async def test_incompatible_image_history_preserves_model_until_reset(self):
        async with create_session(
            "vision", client_factory=self.factory,
            model_inputs={"vision": ["text", "image"], "small": ["text"]},
        ) as session:
            image = {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="}
            history = await session.prompt("看图", images=[image])
            old_model = session.model
            with self.assertRaisesRegex(ValueError, "图片"):
                session.set_model("small")
            self.assertIs(session.model, old_model)
            self.assertEqual(session.model_name, "vision")
            self.assertEqual(session.messages, history)
            await session.prompt("再看一次")
            self.assertEqual(self.create.await_args.kwargs["model"], "vision")
            session.reset()
            self.assertIsNone(session.set_model("small"))
            self.assertEqual(session.model_name, "small")

    async def test_busy_session_rejects_model_switch(self):
        started = asyncio.Event()

        async def pending(**request):
            started.set()
            await asyncio.Event().wait()

        self.create.side_effect = pending
        async with create_session(
            "small", client_factory=self.factory, model_inputs={"large": ["text"]},
        ) as session:
            task = asyncio.create_task(session.prompt("等待"))
            try:
                await asyncio.wait_for(started.wait(), timeout=2)
                with self.assertRaises(RuntimeError):
                    session.set_model("large")
                self.assertEqual(session.model_name, "small")
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            session.set_model("large")
            self.assertEqual(session.model_name, "large")
