import asyncio
import os
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.context.context_files import render_project_context
from water_agent.coding_agent.core import app
from water_agent.coding_agent.core.app import run_prompt


def make_client(create):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        close=AsyncMock(),
    )


class RunPromptTests(unittest.IsolatedAsyncioTestCase):
    async def test_creates_client_runs_prompt_and_closes_client(self):
        reply = SimpleNamespace(content="Hello!", tool_calls=None)
        choice = SimpleNamespace(message=reply, finish_reason="stop")
        create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
        client = make_client(create)
        factory = Mock(return_value=client)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}, clear=True):
            history = await run_prompt(
                "Say hello.", "test-model", client_factory=factory, base_url="https://example.invalid/v1"
            )

        factory.assert_called_once_with(api_key="fake-key", base_url="https://example.invalid/v1")
        create.assert_awaited_once_with(
            model="test-model",
            messages=[{"role": "user", "content": "Say hello."}],
        )
        self.assertEqual(history, [
            {"role": "user", "content": [{"type": "text", "text": "Say hello."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Hello!"}], "stop_reason": "stop"},
        ])
        client.close.assert_awaited_once()

    async def test_empty_context_keeps_user_first(self):
        reply = SimpleNamespace(content="完成", tool_calls=None)
        choice = SimpleNamespace(message=reply, finish_reason="stop")
        create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}):
            history = await run_prompt(
                "检查代码", "test-model", client_factory=Mock(return_value=make_client(create)),
                system_prompt=render_project_context([]),
            )
        self.assertEqual(create.await_args.kwargs["messages"], [{"role": "user", "content": "检查代码"}])
        self.assertEqual([m["role"] for m in history], ["user", "assistant"])

    async def test_project_context_is_first_and_only_once_across_tool_calls(self):
        prompt = render_project_context([{"path": "F:/work/AGENTS.md", "content": "先跑测试"}])
        call = SimpleNamespace(
            id="call-read", function=SimpleNamespace(name="read", arguments='{"path":"note.txt"}'),
        )
        first = SimpleNamespace(content=None, tool_calls=[call])
        last = SimpleNamespace(content="完成", tool_calls=None)
        create = AsyncMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(message=first, finish_reason="tool_calls")]),
            SimpleNamespace(choices=[SimpleNamespace(message=last, finish_reason="stop")]),
        ])
        with TemporaryDirectory() as cwd, patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}):
            (Path(cwd) / "note.txt").write_text("笔记", encoding="utf-8")
            history = await run_prompt(
                "检查代码", "test-model", client_factory=Mock(return_value=make_client(create)),
                system_prompt=prompt, cwd=cwd, enabled_tools=["read"],
            )

        self.assertEqual(history[0], {"role": "system", "content": [{"type": "text", "text": prompt}]})
        self.assertEqual(history[-1]["content"][0]["text"], "完成")
        initial, followup = [item.kwargs["messages"] for item in create.await_args_list]
        self.assertEqual(initial, [
            {"role": "system", "content": prompt},
            {"role": "user", "content": "检查代码"},
        ])
        self.assertEqual(followup[:2], initial)
        self.assertEqual([m["role"] for m in followup], ["system", "user", "assistant", "tool"])
        self.assertEqual(followup[-1]["content"], "笔记")

    async def test_closes_client_when_run_is_cancelled(self):
        create = AsyncMock(side_effect=asyncio.CancelledError())
        client = make_client(create)
        factory = Mock(return_value=client)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}, clear=True):
            with self.assertRaises(asyncio.CancelledError):
                await run_prompt("Say hello.", "test-model", client_factory=factory)

        create.assert_awaited_once()
        client.close.assert_awaited_once()


class RunPromptImageTests(unittest.IsolatedAsyncioTestCase):
    async def test_text_only_model_rejects_images_before_creating_client(self):
        factory = Mock()
        with self.assertRaisesRegex(ValueError, "demo.*图片"):
            await run_prompt(
                "看图", "demo", client_factory=factory, model_input=["text"],
                images=[{"type": "image", "mime_type": "image/gif", "data": "R0lGODlh"}],
            )
        factory.assert_not_called()

    async def run_with_images(self, images):
        client = make_client(AsyncMock())
        model = AsyncMock(return_value={
            "role": "assistant", "content": [{"type": "text", "text": "完成"}], "stop_reason": "stop",
        })
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}), patch(
            "water_agent.coding_agent.models.clients.OpenAIChatModel", return_value=model,
        ):
            history = await run_prompt(
                "看图", "test-model", client_factory=Mock(return_value=client),
                system_prompt="简短回答", images=images,
            )
        client.close.assert_awaited_once()
        return history

    async def test_images_follow_text_without_changing_system_or_input(self):
        gif = {"type": "image", "mime_type": "image/gif", "data": "R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=="}
        png = {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="}
        for images in ([gif], [gif, png]):
            with self.subTest(count=len(images)):
                expected = deepcopy(images)
                system, user, assistant = await self.run_with_images(images)
                self.assertEqual(system, {"role": "system", "content": [{"type": "text", "text": "简短回答"}]})
                self.assertEqual(user, {"role": "user", "content": [{"type": "text", "text": "看图"}, *expected]})
                self.assertEqual(images, expected)
                self.assertEqual(assistant["role"], "assistant")

    async def test_none_and_empty_images_keep_text_only_user_message(self):
        for images in (None, []):
            with self.subTest(images=images):
                history = await self.run_with_images(images)
                self.assertEqual(history[1], {"role": "user", "content": [{"type": "text", "text": "看图"}]})

    async def test_image_survives_openai_tool_round_trip(self):
        data = "R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=="
        image = {"type": "image", "mime_type": "image/gif", "data": data}
        call = SimpleNamespace(id="read-1", function=SimpleNamespace(name="read", arguments='{"path":"note.txt"}'))
        first = SimpleNamespace(content=None, tool_calls=[call])
        last = SimpleNamespace(content="完成", tool_calls=None)
        create = AsyncMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(message=first, finish_reason="tool_calls")]),
            SimpleNamespace(choices=[SimpleNamespace(message=last, finish_reason="stop")]),
        ])
        with TemporaryDirectory() as cwd, patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}):
            (Path(cwd) / "note.txt").write_text("说明", encoding="utf-8")
            history = await run_prompt(
                "看图", "test-model", client_factory=Mock(return_value=make_client(create)),
                cwd=cwd, enabled_tools=["read"], system_prompt="简短回答", images=[image],
            )

        initial, followup = [item.kwargs["messages"] for item in create.await_args_list]
        self.assertEqual(initial, [
            {"role": "system", "content": "简短回答"},
            {"role": "user", "content": [
                {"type": "text", "text": "看图"},
                {"type": "image_url", "image_url": {"url": f"data:image/gif;base64,{data}"}},
            ]},
        ])
        self.assertEqual(followup[:2], initial)
        self.assertEqual(followup[-1], {"role": "tool", "tool_call_id": "read-1", "content": "说明"})
        self.assertEqual(history[1]["content"][1], image)

    async def test_closes_client_when_session_prompt_raises(self):
        client = make_client(AsyncMock())
        images = [{"type": "image", "mime_type": "image/gif", "data": "R0lGODlh"}]
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}),
            patch("water_agent.coding_agent.core.app.AgentSession.prompt", side_effect=RuntimeError("会话失败")) as prompt,
        ):
            with self.assertRaisesRegex(RuntimeError, "会话失败"):
                await run_prompt(
                    "看图", "test-model", client_factory=Mock(return_value=client), images=images,
                )

        prompt.assert_awaited_once_with("看图", images=images, on_event=None)
        client.close.assert_awaited_once()


class CreateSessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}))
        self.create = AsyncMock()
        self.client = make_client(self.create)
        self.factory = Mock(return_value=self.client)

    async def test_two_prompts_share_history_and_one_client_until_exit(self):
        def reply(text):
            message = SimpleNamespace(content=text, tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

        self.create.side_effect = [reply("记住了。"), reply("小明。")]
        async with app.create_session(
            "test-model", client_factory=self.factory, system_prompt="简短回答",
        ) as session:
            await session.prompt("我叫小明")
            self.client.close.assert_not_awaited()
            history = await session.prompt("我叫什么？")
            self.client.close.assert_not_awaited()

        self.factory.assert_called_once_with(api_key="fake-key")
        self.client.close.assert_awaited_once()
        first, second = [call.kwargs["messages"] for call in self.create.await_args_list]
        self.assertEqual(first, [
            {"role": "system", "content": "简短回答"},
            {"role": "user", "content": "我叫小明"},
        ])
        self.assertEqual(second, [
            *first,
            {"role": "assistant", "content": "记住了。"},
            {"role": "user", "content": "我叫什么？"},
        ])
        self.assertEqual(len(history), 5)
        self.assertEqual(history[-1]["content"], [{"type": "text", "text": "小明。"}])

    async def test_closes_client_if_caller_raises(self):
        with self.assertRaisesRegex(RuntimeError, "输入失败"):
            async with app.create_session("test-model", client_factory=self.factory):
                raise RuntimeError("输入失败")
        self.client.close.assert_awaited_once()

    async def test_closes_client_if_session_setup_fails(self):
        with patch("water_agent.coding_agent.core.app.AgentSession", side_effect=ValueError("初始化失败")):
            with self.assertRaisesRegex(ValueError, "初始化失败"):
                async with app.create_session("test-model", client_factory=self.factory):
                    self.fail("会话初始化失败时不应进入上下文")
        self.client.close.assert_awaited_once()
