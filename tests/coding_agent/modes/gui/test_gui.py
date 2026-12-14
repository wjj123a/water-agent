import asyncio
import io
import json
import os
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.core.startup import SessionFiles
from water_agent.coding_agent.main import main
from water_agent.coding_agent.modes.gui import Bridge, Desktop, page
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.tools.read import create_read_tool


def answer(text):
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


class DesktopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.files = SessionFiles(self.root, self.root / "home", "sessions")
        self.seen = []

        async def model(history, **options):
            self.seen.append(history.copy())
            return answer("收到 **问题**")

        self.session = AgentSession(model, {"read": create_read_tool(self.root)}, cwd=self.root, model_name="test",
                                    system_prompt="private-system", store_factory=self.files)
        self.live = SimpleNamespace(session=self.session, trusted=False, resources=SimpleNamespace(theme="system"))
        self.gui = Desktop(self.live, self.files.directory)
        self.addAsyncCleanup(self.gui.close)

    async def do(self, kind, **values):
        return await self.gui.command({"type": kind, **values})

    async def finish(self):
        async with asyncio.timeout(4):
            while (state := await self.do("sync"))["busy"]:
                await asyncio.sleep(0.01)
            return state

    async def test_first_prompt_history_and_restore(self):
        initial = await self.do("state")
        self.assertEqual(initial["messages"], [])
        self.assertFalse(self.files.directory.exists())
        self.assertTrue((await self.do("prompt", text="第一问"))["busy"])
        state = await self.finish()
        self.assertNotIn("private-system", json.dumps(state))
        self.assertEqual([row["role"] for row in state["messages"]], ["user", "assistant"])
        self.assertEqual(state["messages"][1]["text"], "收到 **问题**")
        self.assertEqual(state["sessions"][0]["id"], initial["id"])
        await self.do("rename", name="调试", tags=["界面"])
        self.assertEqual((await self.do("new"))["messages"], [])
        restored = await self.do("switch", id=initial["id"])
        self.assertEqual(restored["title"], "调试")
        self.assertEqual(restored["tags"], ["界面"])
        self.assertEqual(restored["messages"], state["messages"])

    async def test_stream_busy_guard_and_cancel(self):
        started = asyncio.Event()

        async def stream(history, on_text_delta):
            on_text_delta("一")
            on_text_delta("二")
            started.set()
            await asyncio.Event().wait()

        self.session.model = stream
        await self.do("prompt", text="你好")
        await asyncio.wait_for(started.wait(), 2)
        self.assertEqual((await self.do("sync"))["stream"], "一二")
        for command in ("new", "switch", "model", "prompt", "reload"):
            with self.assertRaises(RuntimeError):
                await self.do(command)
        self.assertFalse((await self.do("cancel"))["busy"])
        self.assertEqual(self.session.get_messages()[0]["role"], "system")
        self.assertFalse(self.files.directory.exists())

    async def test_failure_keeps_draft_and_next_turn_works(self):
        async def fail(history, **options):
            raise ValueError("暂时不可用")

        previous, self.session.model = self.session.model, fail
        await self.do("prompt", text="保留我")
        state = await self.finish()
        self.assertIn("暂时不可用", state["error"])
        self.assertEqual(state["draft"], "保留我")
        self.session.model = previous
        await self.do("prompt", text="再来")
        self.assertFalse((await self.finish()).get("error"))

    async def test_file_picker_grants_only_and_no_arbitrary_history_paths(self):
        target = self.root / "测试.md"
        target.write_text("文件内容", encoding="utf-8")
        with self.assertRaises(ValueError):
            await self.do("prompt", text="读", files=[str(target)])
        with self.assertRaises(ValueError):
            await self.do("switch", id=str(target))
        attachment = self.gui.attach([target])[0]
        await self.do("prompt", text="阅读", files=[attachment["id"]])
        await self.finish()
        self.assertIn("文件内容", self.seen[0][-1]["content"][0]["text"])
        with self.assertRaises(ValueError):
            await self.do("prompt", text="再次读", files=[attachment["id"]])

    async def test_tools_tree_and_fork(self):
        (self.root / "a.txt").write_text("内容", encoding="utf-8")

        async def read(history, **options):
            if history[-1]["role"] == "user":
                return {"role": "assistant", "content": [
                    {"type": "tool_call", "id": "read-1", "name": "read", "arguments": {"path": "a.txt"}}]}
            return answer("完成")

        self.session.model = read
        await self.do("prompt", text="读文件")
        state = await self.finish()
        result = next(row for row in state["messages"] if row["role"] == "tool")
        self.assertEqual(result["name"], "read")
        self.assertEqual(result["text"], "内容")
        self.assertEqual(len(state["tree"]), 4)
        fork = await self.do("fork", id=state["tree"][-1]["id"])
        self.assertNotEqual(fork["id"], state["id"])
        self.assertEqual(len(fork["tree"]), 3)

    async def test_tool_result_visible_while_next_turn_is_running(self):
        (self.root / "a.txt").write_text("文件已读取", encoding="utf-8")
        wait = asyncio.Event()

        async def model(history, **options):
            if history[-1]["role"] == "user":
                return {"role": "assistant", "content": [
                    {"type": "tool_call", "id": "c", "name": "read", "arguments": {"path": "a.txt"}}]}
            wait.set()
            await asyncio.Event().wait()

        self.session.model = model
        await self.do("prompt", text="读取")
        await asyncio.wait_for(wait.wait(), 2)
        self.assertEqual((await self.do("sync"))["tools"][0]["text"], "文件已读取")
        self.assertEqual((await self.do("sync", toolOffset=1))["tools"], [])
        self.assertEqual((await self.do("cancel"))["messages"][-1]["role"], "tool")

    async def test_bridge_rejects_requests_from_other_pages(self):
        bridge = Bridge(asyncio.get_running_loop(), self.gui, lambda _: self.live)
        self.assertIn("error", bridge.request("not-this-window", {"type": "state"}))
        result = await asyncio.to_thread(bridge.request, bridge._key, {"type": "state"})
        self.assertEqual(result["data"]["id"], self.session.session_id)

    async def test_no_stream_and_keyboard_draft(self):
        desktop = Desktop(self.live, None, stream=False)
        async def nonstream(history):
            return answer("非流式回答")
        self.session.model = nonstream
        await desktop.command({"type": "prompt", "text": "测试"})
        async with asyncio.timeout(2):
            while (state := await desktop.command({"type": "sync"}))["busy"]:
                await asyncio.sleep(.01)
        self.assertEqual(state["messages"][-1]["text"], "非流式回答")

    async def test_no_session_and_unsafe_messages(self):
        gui = Desktop(self.live, None)
        self.session.messages += [answer('<script>alert(1)</script> ![leak](https://example.org)\n\n'
                                         '\x60\x60\x60python\nprint("ok")\n\x60\x60\x60')]
        state = await gui.command({"type": "state"})
        self.assertFalse(state["sessions"])
        self.assertNotIn('"tag": "script"', json.dumps(state))
        self.assertNotIn('"tag": "img"', json.dumps(state))
        for data in ({"type": "switch", "id": "wrong"}, {"type": "prompt", "text": "  "}, {"type": "eval"}):
            with self.assertRaises(ValueError):
                await gui.command(data)


class WindowTests(unittest.TestCase):
    def test_gui_starts_before_live_session_exists(self):
        with TemporaryDirectory() as tmp, patch.object(Path, "home", return_value=Path(tmp)), \
             patch.dict(os.environ, {"OPENAI_API_KEY":"test"}), patch("webview.create_window") as create, \
             patch("webview.start") as start:
            client = Mock(close=AsyncMock())
            self.assertEqual(main(["--gui", "--model", "test", "--cwd", tmp], client_factory=lambda **kw: client), 0)
            create.assert_called_once()
            start.assert_called_once()
            client.close.assert_awaited_once()

    def test_cli_reuses_settings_and_never_prompts_in_terminal(self):
        with TemporaryDirectory() as tmp, patch.object(Path, "home", return_value=Path(tmp)), \
             patch("builtins.input", side_effect=AssertionError), patch("water_agent.coding_agent.modes.gui.run_gui", return_value=0) as run:
            self.assertEqual(main(["--gui", "--agnes", "--cwd", tmp]), 0)
            self.assertEqual(run.call_count, 1)
            self.assertFalse(run.call_args.args[0].trusted)
            self.assertEqual(run.call_args.args[0].cwd, Path(tmp).resolve())

    def test_gui_rejects_conflicting_modes(self):
        for args in (["--mode", "rpc"], ["-p"], ["--interactive"], ["question"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--gui", *args])

    def test_workspace_picker_does_not_inherit_command_line_trust(self):
        with TemporaryDirectory() as tmp, patch.object(Path, "home", return_value=Path(tmp)), \
             patch("water_agent.coding_agent.modes.gui.run_gui", return_value=0) as run:
            new = Path(tmp) / "other"
            new.mkdir()
            self.assertEqual(main(["--gui", "--agnes", "--approve", "--cwd", tmp]), 0)
            live, original, workspace = run.call_args.args
            self.assertTrue(live.trusted)
            target = workspace(new)
            self.assertFalse(target.trusted)
            self.assertNotEqual(original, target.resources.options["store_factory"].directory)

    def test_bundled_page_contains_no_credentials_or_external_scripts(self):
        with patch.dict(os.environ, {"AGNES_API_KEY": "never-in-the-window"}):
            html = page()
        self.assertNotIn("never-in-the-window", html)
        self.assertNotIn(".innerHTML", html)
        self.assertIn("pywebviewready", html)
        self.assertIn("Content-Security-Policy", html)
        self.assertNotIn("<script src=", html)
