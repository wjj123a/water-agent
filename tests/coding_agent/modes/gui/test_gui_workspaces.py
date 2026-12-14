import asyncio
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from water_agent.coding_agent.config.settings import merge_settings
from water_agent.coding_agent.core.startup import SessionFiles
from water_agent.coding_agent.main import main
from water_agent.coding_agent.modes.gui import Bridge, Desktop
from water_agent.coding_agent.modes.gui.workspaces import Workspaces
from water_agent.coding_agent.session.session import AgentSession


class SampleLive:
    def __init__(self, root: Path):
        self.cwd = root
        self.user_dir = root.parent / "home"
        self.trusted = False
        factory = SessionFiles(root, self.user_dir, None)
        self.resources = SimpleNamespace(theme="system", options={"store_factory": factory})
        self.closed = False

        async def model(history, **kwargs):
            self.text = history[-1]["content"][0]["text"]
            return {"role": "assistant", "content": [{"type": "text", "text": "收到"}]}

        self.session = AgentSession(model, {}, cwd=root, model_name="test", store_factory=factory)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.closed = True


class WorkspaceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.a, self.b = self.root / "项目一", self.root / "项目二"
        self.a.mkdir()
        self.b.mkdir()
        self.live = SampleLive(self.a)
        self.gui = Desktop(self.live, self.live.resources.options["store_factory"].directory)
        self.bridge = Bridge(asyncio.get_running_loop(), self.gui, SampleLive)
        self.hub = self.bridge._hub
        self.addAsyncCleanup(self.bridge._close)

    async def send(self, kind, **data):
        return await self.bridge._dispatch({"type": kind, **data})

    async def test_persist_pin_alias_reopen_remove_without_deleting_files(self):
        second = await self.hub.select(self.b)
        (self.b / "keep").touch()
        state = await self.send("state")
        self.assertEqual(len(state["workspaces"]), 2)
        key = state["workspaceId"]
        await self.send("workspace_edit", id=key, alias="常用", pinned=True)
        await self.hub.select(self.a)
        later = Workspaces(self.gui, SampleLive)
        self.assertEqual(later.rows()[0]["name"], "常用")
        self.assertFalse(later.rows()[0]["opened"])
        await self.send("workspace_remove", id=key)
        self.assertTrue((self.b / "keep").exists())
        self.assertTrue(second.live.closed)
        self.assertEqual(len(Workspaces(self.gui, SampleLive).rows()), 1)

    async def test_independent_busy_session_and_files(self):
        started = asyncio.Event()

        async def model(history, on_text_delta):
            on_text_delta("一")
            started.set()
            await asyncio.Event().wait()

        first = (await self.send("state"))["workspaceId"]
        self.live.session.model = model
        await self.send("prompt", text="独立")
        await asyncio.wait_for(started.wait(), 2)
        await self.hub.select(self.b)
        self.assertFalse((await self.send("state"))["busy"])
        with self.assertRaises(RuntimeError):
            await self.send("cancel", workspaceId=first)
        with self.assertRaises(RuntimeError):
            await self.send("workspace_remove", id=first)
        self.assertTrue(self.gui.busy)
        await self.send("workspace_select", id=first)
        self.assertEqual((await self.send("sync"))["stream"], "一")
        await self.send("cancel")

    async def test_preferences_and_invalid_paths(self):
        await self.send("preferences", changes={"fontSize": 17, "sendKey": "ctrl", "reduceTransparency": True})
        state = await self.send("state")
        self.assertEqual(state["preferences"]["fontSize"], 17)
        self.assertTrue(Workspaces(self.gui, SampleLive).preferences["reduceTransparency"])
        for changes in ({"fontSize": 99}, {"sendKey": "foo"}, {"reduceTransparency": "false"}, {"tools": True}):
            with self.assertRaises(ValueError):
                await self.send("preferences", changes=changes)
        with self.assertRaises(ValueError):
            await self.send("workspace_select", id=str(self.root))
        self.assertIs(self.hub.current, self.gui)

    async def test_chinese_file_and_folder_are_expanded_at_send(self):
        folder = self.a / "源 码"
        folder.mkdir()
        path = folder / "例子.py"
        path.write_text("旧内容", encoding="utf-8")
        (self.a / ".env").write_text("private")
        (self.a / "node_modules").mkdir()
        (self.a / "node_modules/hide.js").touch()
        self.assertEqual([r["path"] for r in (await self.send("suggest", query=""))["items"]],
                         ["源 码", "源 码/例子.py"])
        self.assertEqual((await self.send("suggest", query="例"))["items"][0]["path"], "源 码/例子.py")
        first = (await self.send("mention", path="源 码"))["files"][0]
        second = (await self.send("mention", path="源 码/例子.py"))["files"][0]
        path.write_text("最新内容", encoding="utf-8")
        await self.send("prompt", text="总结", files=[first["id"], second["id"]])
        await self.gui.task
        self.assertIn("例子.py", self.live.text)
        self.assertIn("最新内容", self.live.text)
        self.assertNotIn("旧内容", self.live.text)
        self.assertNotIn("private", self.live.text)
        state = await self.send("state")
        self.assertEqual(state["title"], "总结")
        self.assertEqual(state["messages"][0]["text"], "总结")
        self.assertIn("@源 码/例子.py", state["messages"][0]["files"])
        self.assertNotIn("最新内容", str(state["messages"]))

    async def test_mentions_cannot_escape_or_follow_links(self):
        other = self.b / "private.txt"
        other.write_text("private")
        for p in ("../项目二/private.txt", str(other), ".env", "missing", "a/../../b", "x:bad"):
            with self.assertRaises((ValueError, OSError)):
                await self.send("mention", path=p)
        local = self.a / "code.py"
        local.touch()
        item = (await self.send("mention", path="code.py"))["files"][0]
        local.unlink()
        try:
            local.symlink_to(other)
        except OSError:
            local.mkdir()
        await self.send("prompt", text="读", files=[item["id"]])
        await self.gui.task
        self.assertTrue((await self.send("sync"))["error"])
        self.assertFalse(hasattr(self.live, "text"))

    async def test_suggestions_follow_workspace_resources(self):
        self.live.session.skills["debug"] = SimpleNamespace(description="调试")
        self.live.session.prompt_templates["hello"] = SimpleNamespace(description="你好")
        commands = {item["name"] for item in (await self.send("state"))["commands"]}
        self.assertTrue({"/skill:debug", "/hello"} <= commands)
        await self.hub.select(self.b)
        self.assertEqual((await self.send("state"))["commands"], [])

    async def test_compaction_preview_is_read_only_and_explains_skip(self):
        empty = await self.send("compact_preview", keep=20000)
        self.assertIn("会话", empty["reason"])
        await self.send("prompt", text="文字" * 500)
        await self.gui.task
        size = self.live.session.session_file.stat().st_size
        plan = await self.send("compact_preview", keep=20000)
        self.assertGreater(plan["estimated"], 0)
        self.assertIn("20,000", plan["reason"])
        self.assertEqual(plan["removed"], 0)
        self.assertEqual((await self.send("compact_preview", keep=1))["removed"], 1)
        with self.assertRaises(ValueError):
            await self.send("compact_preview", keep=0)
        self.assertEqual(self.live.session.session_file.stat().st_size, size)
        self.live.session.compact = AsyncMock(return_value="compacted")
        await self.send("compact", keep=1, focus="路径")
        self.live.session.compact.assert_awaited_once_with(keep_recent_tokens=1, custom_instructions="路径")

    async def test_persist_compaction_model_override(self):
        with patch.object(Path, "home", return_value=self.root), patch.dict(os.environ, {"OPENAI_API_KEY":"test"}), \
             patch("water_agent.coding_agent.modes.gui.run_gui", return_value=0) as launch:
            main(["--gui", "--model", "demo", "--cwd", str(self.a), "--context-window", "32000"],
                 client_factory=lambda **kwargs: SimpleNamespace(close=AsyncMock()))
            live = launch.call_args.args[0]
            async with live:
                gui = Desktop(live, self.root / "sessions")
                await gui.command({"type":"compaction_settings", "scope":"model", "keep":5000,
                                   "reserve":2048, "enabled":True})
                self.assertEqual(live.session.context_budget.auto_keep_tokens, 5000)
                self.assertEqual(live.session.context_budget.reserve_tokens, 2048)
                path = self.root / ".water_agent/settings.json"
                saved = json.loads(path.read_text())
                self.assertEqual(saved["compaction"]["modelOverrides"]["openai/demo"]["keepRecentTokens"], 5000)
                with self.assertRaises(ValueError):
                    await gui.command({"type":"compaction_settings", "scope":"model", "keep":1,
                                       "reserve":32000, "enabled":True})
                self.assertEqual(json.loads(path.read_text()), saved)
                await gui.command({"type":"compaction_settings", "scope":"reset"})
                self.assertEqual(live.session.keep_recent_tokens, 20000)

    def test_model_setting_layers(self):
        cfg = merge_settings({"compaction":{"keepRecentTokens":5000,"modelOverrides":{"a":{"reserveTokens":300}}}},
                             {"compaction":{"modelOverrides":{"a":{"keepRecentTokens":600}}}}, {}, project_trusted=True)
        self.assertEqual(cfg["compaction"]["modelOverrides"]["a"], {"reserveTokens":300,"keepRecentTokens":600})
