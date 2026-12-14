import asyncio
import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent import Agent, AgentResult, ContextBudget, ContextBudgetExceeded, create_agent
from water_agent.coding_agent.session.store import SessionStore


def reply(value, reason="stop", calls=None):
    message = SimpleNamespace(content=value, tool_calls=calls)
    choice = SimpleNamespace(message=message, finish_reason=reason)
    return SimpleNamespace(choices=[choice])


def chunk(text, finish=None):
    delta = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish)])


class SdkTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"AGNES_API_KEY": "demo-only", "OPENAI_API_KEY": "fake"}))
        self.create = AsyncMock()
        self.close = AsyncMock()
        self.factory = Mock(return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)), close=self.close))

    def agent(self, **options):
        return create_agent(agnes=True, cwd=self.root, client_factory=self.factory, **options)

    async def test_public_api_reuses_client_and_returns_structured_result_without_printing(self):
        first = reply("收到")
        first.usage = SimpleNamespace(prompt_tokens=9, completion_tokens=2, total_tokens=11)
        self.create.side_effect = [first, reply("ABC")]
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            async with self.agent(persist=False) as agent:
                self.assertIsInstance(agent, Agent)
                result = await agent.prompt("记住 ABC")
                self.assertIsInstance(result, AgentResult)
                self.assertTrue(result.ok)
                self.assertEqual((result.text, result.stop_reason, result.usage["total_tokens"]), ("收到", "stop", 11))
                agent.messages[0]["content"].clear()
                self.assertEqual((await agent.prompt("代号？")).text, "ABC")
                self.assertIsNone(agent.session_file)
                self.close.assert_not_awaited()
        self.assertEqual((out.getvalue(), err.getvalue()), ("", ""))
        self.assertEqual(self.create.await_args.kwargs["messages"][0]["content"], "记住 ABC")
        self.assertNotIn("tools", self.create.await_args.kwargs)
        self.factory.assert_called_once_with(api_key="demo-only", base_url="https://api.agnes-ai.cn/v1")
        self.close.assert_awaited_once()
        self.assertFalse(list(self.root.rglob("*.jsonl")))
        with self.assertRaises(RuntimeError):
            await agent.prompt("关闭后")
        with self.assertRaises(RuntimeError):
            agent.subscribe(print)

    async def test_streaming_multiple_subscribers_and_idempotent_unsubscribe(self):
        async def stream():
            yield chunk("你")
            yield chunk("好", "stop")
        self.create.side_effect = [stream(), reply("继续")]
        async with self.agent(persist=False) as agent:
            seen = []
            unsubscribe = agent.subscribe(lambda event: event.clear())
            remove = agent.subscribe(seen.append)
            result = await agent.prompt("开始")
            self.assertEqual(result.text, "你好")
            sequence = ["agent_start", "turn_start", "message_start", "text_delta", "message_update",
                        "text_delta", "message_update", "message_end", "turn_end", "agent_end"]
            self.assertEqual([e["type"] for e in seen], sequence)
            self.assertEqual(seen[-1]["text"], result.text)
            unsubscribe()
            remove()
            remove()
            await agent.prompt("再来")
            self.assertEqual(len(seen), len(sequence))
            self.assertNotIn("stream", self.create.await_args.kwargs)

    async def test_resume_path_recent_project_guard_and_lazy_save(self):
        self.create.side_effect = [reply("记住了"), reply("ABC"), reply("完成")]
        async with self.agent(session_dir="logs") as agent:
            self.assertIsNone(agent.session_file)
            self.assertFalse((self.root / "logs").exists())
            await agent.prompt("代号 ABC")
            path = agent.session_file
        self.assertTrue(path.is_file())
        self.assertNotIn(b"demo-only", path.read_bytes())
        async with self.agent(resume=path) as agent:
            self.assertEqual(len(agent.messages), 2)
            self.assertEqual((await agent.prompt("代号？")).text, "ABC")
        async with self.agent(session_dir="logs", continue_recent=True) as agent:
            self.assertEqual(agent.session_file, path)
            self.assertEqual(len(agent.messages), 4)
            await agent.prompt("继续")
        self.assertEqual(len(SessionStore.open(path).get_messages()), 6)
        other = self.root / "other"
        other.mkdir()
        with self.assertRaises(ValueError):
            async with create_agent(agnes=True, cwd=other, resume=path, client_factory=self.factory):
                self.fail("不应跨工作区恢复会话")
        self.assertEqual(self.factory.call_count, 3)
        self.assertEqual(self.close.await_count, 3)

    async def test_workspace_tools_emit_events_while_non_streaming(self):
        (self.root / "a.txt").write_text("ABC", encoding="utf-8")
        call = SimpleNamespace(id="r", function=SimpleNamespace(name="read", arguments='{"path":"a.txt"}'))
        self.create.side_effect = [reply(None, "tool_calls", [call]), reply("ABC")]
        async with self.agent(enabled_tools=["read"], persist=False) as agent:
            events = []
            agent.subscribe(events.append)
            self.assertEqual((await agent.prompt("读 a.txt", stream=False)).text, "ABC")
        self.assertEqual(self.create.await_args.kwargs["messages"][-1]["content"], "ABC")
        self.assertEqual([e["type"] for e in events if e["type"].startswith("tool_")],
                         ["tool_execution_start", "tool_execution_end"])
        self.assertNotIn("stream", self.create.await_args.kwargs)

    async def test_model_error_and_truncation_keep_diagnostics_in_result(self):
        self.create.side_effect = [ConnectionError("offline"), reply("部分", "length")]
        async with self.agent(persist=False, retry={"max_retries": 0}) as agent:
            failed = await agent.prompt("第一问")
            self.assertFalse(failed.ok)
            self.assertEqual((failed.stop_reason, failed.error), ("error", "offline"))
            partial = await agent.prompt("第二问")
            self.assertFalse(partial.ok)
            self.assertEqual(partial.text, "部分")
            self.assertIn("截断", partial.error)

    async def test_close_on_exception_and_budget_failure(self):
        with self.assertRaises(ContextBudgetExceeded):
            async with self.agent(context_budget=ContextBudget(2)) as agent:
                await agent.prompt("超出预算")
        self.create.assert_not_awaited()
        self.close.assert_awaited_once()
        self.assertFalse(list(self.root.rglob("*.jsonl")))

    async def test_exit_cancels_inflight_model_before_closing(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()
        async def block(**kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                self.close.assert_not_awaited()
                cancelled.set()

        self.create.side_effect = block
        async with self.agent(persist=False) as agent:
            pending = asyncio.create_task(agent.prompt("等待"))
            await asyncio.wait_for(started.wait(), 2)
            with self.assertRaises(RuntimeError):
                await agent.prompt("重复请求")
        with self.assertRaises(asyncio.CancelledError):
            await pending
        self.assertTrue(cancelled.is_set())
        self.close.assert_awaited_once()

    async def test_invalid_options_rejected_before_client_creation(self):
        for options in ({"resume": "a", "continue_recent": True}, {"persist": False, "resume": "a"},
                        {"persist": False, "continue_recent": True}, {"base_url": "https://example.invalid"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                async with self.agent(**options):
                    self.fail("不应进入无效会话")
        self.factory.assert_not_called()

    async def test_restored_model_still_uses_configured_base_url(self):
        config = self.root / ".water_agent" / "settings.json"
        config.parent.mkdir()
        config.write_text('{"model_name":"demo","base_url":"https://example.invalid/v1"}', encoding="utf-8")
        self.create.return_value = reply("好")
        for resume in (False, True):
            async with create_agent(cwd=self.root, continue_recent=resume, client_factory=self.factory) as agent:
                await agent.prompt("你好")
            self.assertEqual(self.factory.call_args.kwargs["base_url"], "https://example.invalid/v1")
        self.assertEqual(len(self.create.await_args.kwargs["messages"]), 3)

    async def test_abort_unblocks_next_prompt_and_reports_cancellation(self):
        entered = asyncio.Event()
        async def block_once(**kwargs):
            if not entered.is_set():
                entered.set()
                await asyncio.Event().wait()
            return reply("恢复成功")

        self.create.side_effect = block_once
        async with self.agent(persist=False) as agent:
            events = []
            agent.subscribe(events.append)
            pending = asyncio.create_task(agent.prompt("取消", stream=False))
            await asyncio.wait_for(entered.wait(), 2)
            await agent.abort()
            with self.assertRaises(asyncio.CancelledError):
                await pending
            self.assertEqual(events[-1]["stop_reason"], "aborted")
            self.assertEqual((await agent.prompt("继续", stream=False)).text, "恢复成功")
            self.assertEqual(len(agent.messages), 2)

    async def test_image_capability_checked_before_request(self):
        image = {"type": "image", "mime_type": "image/gif", "data": "R0lGODlh"}
        self.create.return_value = reply("图")
        async with self.agent(persist=False) as agent:
            with self.assertRaises(ValueError):
                await agent.prompt("看图", images=[image])
            self.create.assert_not_awaited()
        async with self.agent(persist=False, model_name="vision",
                              model_inputs={"vision": ["text", "image"]}) as agent:
            await agent.prompt("看图", images=[image])
        content = self.create.await_args.kwargs["messages"][-1]["content"]
        self.assertEqual(content[1]["image_url"]["url"], "data:image/gif;base64,R0lGODlh")

    async def test_custom_model_and_compaction_reopen(self):
        summary = "## 目标\n记住 ABC\n## 约束与偏好\n无\n## 进展\n已记录\n## 关键决策\n无\n## 下一步\n等待\n## 关键上下文\nABC"
        self.create.side_effect = [reply("明白"), reply("好的"), reply(summary)]
        async with create_agent("demo", cwd=self.root, client_factory=self.factory) as agent:
            await agent.prompt("代号 ABC")
            await agent.prompt("请待命")
            node = await agent.compact(keep_recent_tokens=5)
            self.assertTrue(node)
            messages = agent.messages
            self.assertIn(summary, messages[0]["content"][0]["text"])
        async with create_agent("demo", cwd=self.root, continue_recent=True, client_factory=self.factory) as restored:
            self.assertEqual(restored.messages, messages)
        self.assertEqual(self.create.await_args.kwargs["model"], "demo")
