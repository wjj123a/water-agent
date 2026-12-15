import asyncio
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.main import main
from water_agent.coding_agent.modes.gui import Bridge, Desktop


class PackageCenterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.home = self.root / "home"
        self.work = self.root / "work"
        self.work.mkdir()
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict(os.environ, {"AGNES_API_KEY": "mock"}))
        self.a = self.root / "a"
        self.b = self.root / "b"
        self.marker = self.root / "marker"
        self.make_pack(self.a, "alpha")
        self.make_pack(self.b, "beta")
        self.config = self.work / ".water_agent/settings.json"
        self.config.parent.mkdir()
        self.config.write_text(json.dumps({"packages": [str(self.a)]}), encoding="utf-8")

    def make_pack(self, folder, name):
        def put(path, value):
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(value, encoding="utf-8")

        put("water-package.json", json.dumps({"name": name.title(), "description": "测试包"}))
        put("extensions/demo.py", f"""
from pathlib import Path
Path({str(self.marker)!r}).touch()
def register(api):
    async def run():
        return [{{"type":"text", "text":"ok"}}]
    api.register_tool({{"name":"{name}_tool","description":"查询数据","parameters":{{"type":"object"}}}},run)
    api.register_command("{name}",lambda args:"ok")
    api.register_provider("{name}_provider",lambda *args:run)
    api.on("tool_call",lambda event:None)
""")
        put(f"skills/{name}/SKILL.md", f"---\nname: {name}\ndescription: 查库存\n---\n正文")
        put(f"prompts/{name}-report.md", "---\ndescription: 生成报告\n---\n报告")
        put("themes/sample.json", json.dumps({"name": name, "colors": {"error": "#ff1111"}}))

    async def launch(self, *options):
        with patch("water_agent.coding_agent.modes.gui.run_gui", return_value=0) as run:
            result = main(["--gui", "--agnes", "--cwd", str(self.work), *options],
                          client_factory=lambda **kw: SimpleNamespace(close=AsyncMock()))
        self.assertEqual(result, 0)
        live, directory, factory = run.call_args.args
        await live.__aenter__()
        bridge = Bridge(asyncio.get_running_loop(), Desktop(live, directory, stream=False), factory)
        self.addAsyncCleanup(bridge._close)
        return bridge

    async def pick(self, bridge, path):
        bridge._window = Mock()
        bridge._window.create_file_dialog.return_value = [str(path)] if path else None
        return await bridge._dispatch({"type": "package_pick", "path": str(self.a)})

    async def apply(self, bridge, paths, confirmed=True):
        return await bridge._dispatch({"type": "package_apply", "confirmed": confirmed,
                                       "selected": [str(p) for p in paths] if paths is not None else None})

    @staticmethod
    def item(center, path):
        return next(i for i in center["items"] if i["path"] == str(path))

    async def test_list_shows_actual_contributions_and_tool_restriction(self):
        bridge = await self.launch("--approve", "--no-tools")
        state = await bridge._dispatch({"type": "state"})
        self.assertEqual(state["activePackages"], ["Alpha"])
        center = await bridge._dispatch({"type": "package_list"})
        self.assertIsNone(center["selected"])
        a = self.item(center, self.a)
        self.assertTrue(a["active"])
        features = {row["name"]: row for row in a["features"]}
        self.assertFalse(features["alpha_tool"]["enabled"])
        self.assertEqual(features["alpha_tool"]["description"], "查询数据")
        for key in ("/alpha", "/skill:alpha", "/alpha-report", "alpha_provider", "tool_call", "alpha"):
            self.assertTrue(features[key]["enabled"], key)
        self.assertNotIn("mock", json.dumps(center))

    async def test_local_pick_no_code_until_confirmed_and_forget_keeps_files(self):
        bridge = await self.launch("--no-approve")
        self.assertEqual(await self.pick(bridge, None), {"cancelled": True})
        with self.assertRaises(ValueError):
            await self.pick(bridge, self.work)
        center = await self.pick(bridge, self.b)
        self.assertFalse(self.item(center, self.b)["active"])
        self.assertFalse(self.marker.exists())
        with self.assertRaises(ValueError):
            await self.apply(bridge, [self.a])
        with self.assertRaises(ValueError):
            await self.apply(bridge, [self.b], confirmed=False)
        self.assertFalse(self.marker.exists())
        state = await self.apply(bridge, [self.b])
        self.assertTrue(self.marker.exists())
        self.assertIn("beta_tool", state["tools"])
        with self.assertRaises(ValueError):
            await bridge._dispatch({"type": "package_forget", "path": str(self.b)})
        await self.apply(bridge, [])
        center = await bridge._dispatch({"type": "package_forget", "path": str(self.b)})
        self.assertNotIn(str(self.b), [i["path"] for i in center["items"]])
        self.assertTrue((self.b / "extensions/demo.py").exists())

    async def test_switch_combine_off_restart_restore_and_scope(self):
        bridge = await self.launch("--approve")
        old_config = self.config.read_bytes()
        await self.pick(bridge, self.b)
        active = await self.apply(bridge, [self.a, self.b])
        self.assertEqual(active["activePackages"], ["Alpha", "Beta"])
        self.assertTrue({"alpha_tool", "beta_tool"} <= set(active["tools"]))
        session = bridge._hub.current.live.session
        session.messages.append({"role": "user", "content": [{"type": "text", "text": "保留本轮"}]})
        changed = await self.apply(bridge, [self.b])
        self.assertIn("保留本轮", str(changed["messages"]))
        self.assertEqual(changed["id"], active["id"])
        self.assertNotIn("alpha_tool", changed["tools"])
        self.assertFalse(session.extensions.tools)
        self.assertEqual((await self.apply(bridge, []))["activePackages"], [])
        restarted = await self.launch("--approve")
        self.assertEqual((await restarted._dispatch({"type": "state"}))["activePackages"], [])
        self.assertEqual((await self.apply(restarted, None))["activePackages"], ["Alpha"])
        self.assertEqual(old_config, self.config.read_bytes())
        other = self.root / "other"
        other.mkdir()
        await bridge._hub.select(other)
        self.assertNotIn(str(self.b), [p["path"] for p in (await bridge._dispatch({"type":"package_list"}))["items"]])

    async def test_selected_project_pack_does_not_bypass_revocation(self):
        bridge = await self.launch("--approve")
        await self.apply(bridge, [self.a])
        changed = await bridge._dispatch({"type": "trust", "choice": "revoke"})
        self.assertEqual(changed["activePackages"], [])
        self.assertNotIn("alpha_tool", changed["tools"])
        self.marker.unlink()
        other = await self.launch("--no-approve")
        self.assertEqual((await other._dispatch({"type": "state"}))["activePackages"], [])
        self.assertFalse(self.marker.exists())

    async def test_failed_activation_does_not_replace_session_or_selection(self):
        bridge = await self.launch("--approve")
        await self.pick(bridge, self.b)
        await self.apply(bridge, [self.a])
        original = bridge._hub.current.live.session
        (self.b / "extensions/demo.py").write_text('raise ValueError("failed")', encoding="utf-8")
        with self.assertRaises(ValueError):
            await self.apply(bridge, [self.b])
        self.assertIs(original, bridge._hub.current.live.session)
        self.assertEqual((await bridge._dispatch({"type": "state"}))["activePackages"], ["Alpha"])
        other = await self.launch("--approve")
        self.assertEqual((await other._dispatch({"type": "state"}))["activePackages"], ["Alpha"])

    async def test_busy_and_no_packages_lock(self):
        locked = await self.launch("--approve", "--no-packages")
        self.assertTrue((await locked._dispatch({"type": "package_list"}))["locked"])
        with self.assertRaises(ValueError):
            await self.apply(locked, [self.a])
        gui = await self.launch("--approve")
        gui._hub.current.task = asyncio.create_task(asyncio.sleep(10))
        with self.assertRaises(RuntimeError):
            await self.apply(gui, [])

    async def test_broken_saved_extension_can_be_disabled_after_restart(self):
        bridge = await self.launch("--no-approve")
        await self.pick(bridge, self.b)
        await self.apply(bridge, [self.b])
        other = await self.launch("--no-approve")
        self.assertEqual((await other._dispatch({"type":"state"}))["activePackages"], ["Beta"])
        (self.b / "extensions/demo.py").write_text('raise RuntimeError("broken")', encoding="utf-8")
        recovery = await self.launch("--no-approve")
        self.assertEqual((await recovery._dispatch({"type":"state"}))["activePackages"], [])
        center = await recovery._dispatch({"type":"package_list"})
        self.assertTrue(center["warning"])
        self.assertTrue(self.item(center, self.b)["removable"])
        await self.apply(recovery, [])
        self.assertFalse((await recovery._dispatch({"type":"package_list"}))["warning"])

    async def test_save_failure_keeps_original_session_and_settings(self):
        bridge = await self.launch("--approve")
        before = bridge._hub.current.live.session
        with patch("water_agent.coding_agent.config.live_settings.save_json", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                await self.apply(bridge, [])
        self.assertIs(bridge._hub.current.live.session, before)
        self.assertIn("alpha_tool", before.tools)
        self.assertIsNone((await bridge._dispatch({"type":"package_list"}))["selected"])

    async def test_sample_pack_preview_and_live_features(self):
        bridge = await self.launch("--no-approve")
        center = await bridge._dispatch({"type":"package_list"})
        item = next(i for i in center["items"] if i["name"] == "电商经营分析")
        self.assertFalse(item["active"])
        self.assertTrue(any(f["name"] == "shop_overview" for f in item["features"]))
        await self.apply(bridge, [item["path"]])
        live = self.item(await bridge._dispatch({"type":"package_list"}), item["path"])
        self.assertEqual(sum(f["enabled"] and f["kind"] == "tools" for f in live["features"]), 6)
        self.assertEqual(len(live["features"]), 9)
        await bridge._dispatch({"type": "prompt", "text": "/shop 7"})
        await bridge._hub.current.task
        self.assertIn("11700.00", (await bridge._dispatch({"type":"state"}))["notice"])
