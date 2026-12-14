import asyncio
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from water_agent.agent.loop import run_agent
from water_agent.ai.models import ModelSpec
from water_agent.coding_agent.cli import choose_trust
from water_agent.coding_agent.compaction import find_cut_point
from water_agent.coding_agent.core.startup import SessionFiles
from water_agent.coding_agent.main import main
from water_agent.coding_agent.modes.interactive import run_interactive
from water_agent.coding_agent.modes.tui import TerminalUI
from water_agent.coding_agent.modes.tui.commands import find_sessions
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore
from water_agent.coding_agent.tools.read import create_read_tool


def answer(text):
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


async def reply(messages, **kwargs):
    return answer("回答")


class TerminalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.files = SessionFiles(self.root, self.root, "sessions")
        self.session = AgentSession(reply, {}, cwd=self.root, model_name="small", store_factory=self.files)
        self.pipe = self.enterContext(create_pipe_input())
        self.lines = []
        self.width = 64
        self.ui = TerminalUI(self.session, color=False, write=self.lines.append, width=lambda: self.width,
                             input=self.pipe, output=DummyOutput())

    async def read(self, data):
        self.pipe.send_text(data)
        return await asyncio.wait_for(self.ui.read_line("你："), 3)

    async def commands(self, *commands):
        items = iter([*commands, "/exit"])

        async def read(_):
            await asyncio.sleep(0.01)
            return next(items)

        await run_interactive(self.session, read_line=read, write_line=self.lines.append,
                              directory=self.files.directory)

    async def test_multiline_chinese_ctrl_c_and_reload_draft(self):
        self.assertEqual(await self.read("第一行\x1b\r第二行\r"), "第一行\n第二行")
        self.assertEqual(await self.read("草稿\x1b[15~"), "/reload")
        self.assertEqual(await self.read("续\r"), "草稿续")
        self.assertEqual(await self.read("\x03"), "/cancel")

    async def test_commands_complete_and_copy(self):
        self.assertIn("/sessions", [c.text for c in self.ui.completer.get_completions(Document("/sess"), None)])
        self.assertIn("small", [c.text for c in self.ui.completer.get_completions(Document("/model sm"), None)])
        await self.session.prompt("中文")
        self.assertEqual(await self.read("\x1by\r"), "回答")

    async def test_input_and_cancellation_during_stream(self):
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def model(messages, *, on_text_delta):
            on_text_delta("处理中")
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        self.session.model = model
        self.pipe.send_text("开始\r")
        task = asyncio.create_task(run_interactive(self.session, read_line=self.ui.read_line,
                                                  write_chunk=self.lines.append, ui=self.ui))
        try:
            await asyncio.wait_for(started.wait(), 3)
            self.pipe.send_text("补充说明\r")
            async with asyncio.timeout(3):
                while "已加入引导队列" not in "\n".join(self.lines):
                    await asyncio.sleep(0.01)
            self.pipe.send_text("\x03")
            await asyncio.wait_for(cancelled.wait(), 3)
            self.pipe.send_text("/exit\r")
            await asyncio.wait_for(task, 3)
            self.assertFalse(self.ui.busy)
            self.assertIn("已取消", "\n".join(self.lines))
            self.assertEqual(self.session.clear_queue()["steering"], [])
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_invalid_and_cancelled_model_selection(self):
        await self.commands("/models", "4", "q")
        self.assertEqual(self.session.model_name, "small")
        self.assertIn("已取消", "\n".join(self.lines))

    async def test_actual_tool_events_render_once_without_publishing_content(self):
        async def model(messages, **kwargs):
            if messages[-1]["role"] == "user":
                return {"role": "assistant", "content": [
                    {"type": "tool_call", "id": "r1", "name": "read", "arguments": {"path": "demo.txt"}}]}
            return answer("收到")

        self.session.model = model
        (self.root / "demo.txt").write_text("工具内容", encoding="utf-8")
        self.session.tools["read"] = create_read_tool(self.root)
        events = []

        def consume(event):
            events.append(event)
            self.ui.handle(event)

        await self.session.prompt("读取", on_event=consume)
        self.assertEqual("\n".join(self.lines).count("工具内容"), 1)
        self.assertNotIn("工具内容", str(events))

    async def test_stream_preview_and_markdown_once(self):
        self.ui.handle({"type": "agent_start"})
        self.ui.handle({"type": "text_delta", "delta": "**你好**"})
        self.assertIn("你好", self.ui.footer())
        self.ui.handle({"type": "text_delta", "delta": "\n\n```python\nprint(123)\n```"})
        self.ui.handle({"type": "message_end", "stop_reason": "stop"})
        self.ui.handle({"type": "agent_end"})
        self.assertIsNone(self.ui._timer)
        result = "\n".join(self.lines)
        self.assertEqual(result.count("你好"), 1)
        self.assertNotIn("**", result)
        self.assertIn("print", result)
        self.assertNotIn("你好", self.ui.footer())
        self.assertIn("small", self.ui.footer())

    async def test_narrow_no_color_and_escape_sequences(self):
        self.width = 12
        self.ui.handle({"type": "message_end", "text": "中文说明\x1b]52;c;AAAA\x07" * 5})
        from prompt_toolkit.utils import get_cwidth
        for line in ("\n".join(self.lines) + "\n" + self.ui.footer()).splitlines():
            self.assertNotRegex(line, r"[\x1b\x07]")
            self.assertLessEqual(get_cwidth(line), self.width)

    async def test_edit_diff_and_collapse_after_batch(self):
        identity = {"tool_name": "edit", "tool_call_id": "1"}
        self.ui.handle({"type": "tool_execution_start", **identity})
        self.ui.handle({"type": "tool_execution_update", **identity,
                        "partial_result": [{"type": "text", "text": "写入中"}]})
        self.assertIn("写入中", self.ui.footer())
        self.session.messages.extend([
            {"role": "assistant", "content": [{"type": "tool_call", "id": "1", "name": "edit",
             "arguments": {"path": "a.py", "edits": [{"oldText": "before", "newText": "after"}]}}]},
            {"role": "tool_result", **identity, "content": [{"type": "text", "text": "done"}]},
        ])
        self.ui.handle({"type": "tool_execution_end", **identity, "is_error": False})
        self.ui.handle({"type": "turn_end"})
        self.assertIn("-before", "\n".join(self.lines))
        self.assertIn("+after", "\n".join(self.lines))
        self.session.messages[-1]["content"][0]["text"] = "long\n" * 30 + "tail"
        self.session.messages[-1]["tool_name"] = "read"
        self.ui.handle({"type": "tool_execution_start", "tool_name": "read", "tool_call_id": "1"})
        self.ui.handle({"type": "tool_execution_end", "tool_name": "read", "tool_call_id": "1", "is_error": False})
        self.ui.handle({"type": "turn_end"})
        self.assertNotIn("tail", "\n".join(self.lines))
        self.ui.expand()
        self.assertIn("tail", "\n".join(self.lines))

    async def test_metadata_search_switch_and_cancel(self):
        await self.commands("/name 任务甲", "/tags 修复 修复", "第一问", "/stats")
        path = self.session.session_file
        leaf = self.session.leaf_id
        self.assertIn("任务甲", "\n".join(self.lines))
        self.assertEqual(SessionStore.open_for_workspace(path, cwd=self.root).tags, ["修复"])
        self.assertEqual(find_sessions(self.files.directory, self.root, "修复")[0][0], path)
        self.assertEqual(find_sessions(self.files.directory, self.root, "第一问")[0][0], path)
        self.assertFalse(find_sessions(self.files.directory, self.root.parent, "任务甲"))
        await self.commands("/new", "/sessions 空空", "/sessions 任务甲", "q")
        self.assertIsNone(self.session.session_file)
        await self.commands("/sessions 任务甲", "1", "/tree", "q")
        self.assertEqual(self.session.leaf_id, leaf)
        self.assertEqual(self.session.session_tags, ["修复"])
        await self.commands("/tags -")
        self.assertEqual(SessionStore.open_for_workspace(path, cwd=self.root).tags, [])

    async def test_invalid_tags_and_fork(self):
        with self.assertRaises(ValueError):
            self.session.set_session_tags(["bad\nvalue"])
        self.session.set_session_tags(["tag"])
        await self.session.prompt("hello")
        self.session.clone()
        self.assertEqual(self.session.session_tags, ["tag"])
        self.assertEqual(SessionStore.open_for_workspace(self.session.session_file, cwd=self.root).tags, ["tag"])

    async def test_read_image_respects_model_and_tool_pairing(self):
        Image.new("RGB", (2, 2)).save(self.root / "a.png")
        for vision in (True, False):
            async def model(messages):
                if len(messages) == 1:
                    return {"role": "assistant", "content": [
                        {"type": "tool_call", "id": str(n), "name": "read", "arguments": {"path": "a.png"}}
                        for n in range(2)]}
                return answer("ok")

            spec = ModelSpec("openai", "m", "openai-completions",
                             input_types=("text", "image") if vision else ("text",))
            history = await run_agent([{"role": "user", "content": [{"type": "text", "text": "看"}]}],
                                      model, {"read": create_read_tool(self.root)}, model_spec=spec,
                                      tool_execution="parallel")
            self.assertEqual([m["role"] for m in history[2:4]], ["tool_result", "tool_result"])
            self.assertIn("图片", history[2]["content"][0]["text"])
            if vision:
                self.assertEqual(history[4]["role"], "user")
                self.assertEqual(sum(b["type"] == "image" for b in history[4]["content"]), 2)
                self.session.messages = history
                self.assertEqual(self.session.get_session_stats()["user_messages"], 1)
                self.assertEqual(find_cut_point(history[:-1], keep_recent_tokens=1).first_kept_index, 1)
            else:
                self.assertNotIn("base64", str(history))
                self.assertNotIn("iVBOR", str(history))
                self.assertEqual(history[4]["role"], "assistant")


class InteractiveCliTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.cwd = self.home / "work"
        self.cwd.mkdir()
        self.user = self.home / ".water_agent"
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"}, clear=True))

    def script(self, script):
        with patch("sys.stdin", io.StringIO(script + "\n/exit\n")), redirect_stdout(io.StringIO()) as output:
            factory = Mock(return_value=Mock(close=AsyncMock()))
            self.assertEqual(main(["--interactive", "--cwd", str(self.cwd), "--model", "m"],
                                  client_factory=factory), 0)
        return output.getvalue()

    def test_trust_explicit_or_inherited_never_prompts(self):
        with patch("builtins.input", side_effect=AssertionError):
            self.assertFalse(choose_trust(self.cwd, self.user, False, True))
            self.assertFalse(choose_trust(self.cwd, self.user, None, False))
            self.user.mkdir()
            (self.user / "trust.json").write_text(json.dumps({str(self.home): True}))
            self.assertTrue(choose_trust(self.cwd, self.user, None, True))

    def test_first_visit_default_once_and_remember(self):
        with patch("builtins.input", side_effect=["", "1", "2"]):
            self.assertFalse(choose_trust(self.cwd, self.user, None, True))
            self.assertTrue(choose_trust(self.cwd, self.user, None, True))
            self.assertFalse((self.user / "trust.json").exists())
            self.assertTrue(choose_trust(self.cwd, self.user, None, True))
        self.assertTrue(choose_trust(self.cwd, self.user, None, False))

    def test_reload_running_cli_preserves_model_history_and_file(self):
        self.user.mkdir()
        path = self.user / "settings.json"
        path.write_text(json.dumps({"model_inputs": {"large": ["text"]}}))
        self.count = 0

        async def create(**kwargs):
            self.count += 1
            if self.count == 1:
                path.write_text(json.dumps({"model_options": {"temperature": 0.7}}))
            else:
                path.write_text("{")
            message = SimpleNamespace(content="答复", tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

        request = AsyncMock(side_effect=create)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=request)), close=AsyncMock())
        script = self.home / "stdin.txt"
        script.write_text("/models\n2\none\n/reload\ntwo\n/reload\nthree\n/exit\n", encoding="utf-8")
        with script.open(encoding="utf-8") as stdin, patch("sys.stdin", stdin), redirect_stdout(io.StringIO()) as out:
            status = main(["--interactive", "--no-stream", "--cwd", str(self.cwd), "--model", "m"],
                          client_factory=Mock(return_value=client))
        self.assertEqual(status, 0)
        self.assertIn("操作失败", out.getvalue())
        self.assertEqual([call.kwargs["model"] for call in request.await_args_list], ["large"] * 3)
        self.assertEqual(request.await_args.kwargs["temperature"], 0.7)
        self.assertEqual([m["content"] for m in request.await_args.kwargs["messages"] if m["role"] == "user"],
                         ["one", "two", "three"])
        logs = list(self.user.rglob("*.jsonl"))
        self.assertEqual(len(logs), 1)
        self.assertEqual(len(SessionStore.open(logs[0]).get_messages()), 6)
        self.assertEqual(client.close.await_count, 2)

    def test_redirected_input_never_asks_trust_or_uses_ansi(self):
        text = self.script("/trust\n/theme dark\n/settings")
        self.assertIn("本次未信任", text)
        self.assertNotIn("\x1b", text)
        self.assertNotIn("始终信任", text)
        self.assertFalse((self.user / "trust.json").exists())

    def test_revoke_stops_project_only_model_when_no_fallback(self):
        config = self.cwd / ".water_agent"
        config.mkdir()
        (config / "settings.json").write_text(json.dumps({"model_name": "private"}))
        self.user.mkdir()
        trust = self.user / "trust.json"
        trust.write_text(json.dumps({str(self.home): True}))
        client = Mock(close=AsyncMock())
        with patch("sys.stdin", io.StringIO("/trust revoke\n/exit\n")), redirect_stdout(io.StringIO()) as out:
            main(["--interactive", "--cwd", str(self.cwd)], client_factory=Mock(return_value=client))
        self.assertFalse(json.loads(trust.read_text())[str(self.cwd)])
        self.assertIn("已撤销", out.getvalue())
        client.close.assert_awaited_once()

    def test_staged_settings_and_project_reload(self):
        config = self.cwd / ".water_agent" / "prompts"
        config.mkdir(parents=True)
        (config / "hello.md").write_text("hello")
        text = self.script("/trust once\n/prompts\n/settings temperature 0.3\n/settings theme dark --save\n"
                           "/settings temperature 5 --save\n/settings\n/trust revoke\n/prompts")
        self.assertEqual(text.count("/hello"), 1)
        self.assertIn("0.3", text)
        self.assertEqual(json.loads((self.user / "settings.json").read_text()), {"theme": "dark"})
        self.assertFalse(json.loads((self.user / "trust.json").read_text())[str(self.cwd)])

    def test_reload_failure_preserves_theme_and_name(self):
        text = self.script("/name 草稿\n/theme light\n/settings theme 不存在 --save\n/reload\n/stats\n/theme")
        self.assertIn("草稿", text)
        self.assertIn("当前主题：light", text)
        self.assertFalse((self.user / "settings.json").exists())
