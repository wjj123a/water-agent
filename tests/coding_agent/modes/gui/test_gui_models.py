import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import httpx

from water_agent.coding_agent.main import main
from water_agent.coding_agent.models import CredentialResolver
from water_agent.coding_agent.models.preferences import chat_ids, refresh_agnes
from water_agent.coding_agent.modes.gui import Desktop
from water_agent.coding_agent.session.store import SessionStore

FLASH = "agnes-2.5-flash"
PRO = "agnes-2.5-pro"


class ModelGuiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.home = self.root / ".water_agent"
        self.home.mkdir()
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"AGNES_API_KEY": "dummy-for-model-test","ANTHROPIC_API_KEY":""}))
        self.create = AsyncMock(return_value=NS(choices=[NS(message=NS(content="收到", tool_calls=None),
                                                           finish_reason="stop")]))
        self.factory = Mock(return_value=NS(chat=NS(completions=NS(create=self.create)), close=AsyncMock()))

    async def launch(self, cwd="work", *options):
        workspace = self.root / cwd
        workspace.mkdir(exist_ok=True)
        with patch("water_agent.coding_agent.modes.gui.run_gui", return_value=0) as run:
            status = main(["--gui", "--agnes", "--cwd", str(workspace), *options], client_factory=self.factory)
            self.assertEqual(status, 0)
            live, directory, _ = run.call_args.args
        await self.enterAsyncContext(live)
        gui = Desktop(live, directory, stream=False)
        self.addAsyncCleanup(gui.close)
        return gui

    async def test_real_cli_switch_changes_request_and_restores_after_restart(self):
        gui = await self.launch()
        state = await gui.command({"type": "state"})
        self.assertIn(PRO, state["models"])
        self.assertIn("agnes-3.0-flash", state["models"])
        self.assertEqual(state["model"], FLASH)
        self.assertNotIn("dummy-for-model-test", json.dumps(state))
        for question, model in (("第一条", FLASH), ("第二条", PRO)):
            if model != FLASH:
                await gui.command({"type": "model", "name": model})
            await gui.command({"type": "prompt", "text": question})
            await gui.task
            self.assertEqual(self.create.await_args.kwargs["model"], model)
        self.assertEqual(len([m for m in self.create.await_args.kwargs["messages"] if m["role"]=="user"]), 2)
        resumed = await self.launch("work", "--continue")
        restored = await resumed.command({"type":"state"})
        self.assertEqual(restored["model"], PRO)
        self.assertEqual(restored["modelPicker"]["recent"][0], PRO)
        await resumed.command({"type":"reload"})
        self.assertEqual(resumed.live.session.model_name, PRO)

    async def test_defaults_precedence_and_no_write_to_old_session(self):
        gui = await self.launch()
        await gui.command({"type":"prompt","text":"one"})
        await gui.task
        path = gui.live.session.session_file
        before = path.read_bytes()
        await gui.command({"type":"model_default", "scope":"global","name":PRO})
        here = await gui.command({"type":"model_default","scope":"workspace","name":"agnes-3.0-flash"})
        self.assertEqual(here["model"], FLASH)
        self.assertEqual((await gui.command({"type":"new"}))["model"], "agnes-3.0-flash")
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(SessionStore.open(path).model_name, FLASH)
        for folder, flags, expected in (("work", [], "agnes-3.0-flash"), ("other", [], PRO),
                                        ("work", ["--model", FLASH], FLASH), ("work", ["--continue"], FLASH)):
            other = await self.launch(folder, *flags)
            self.assertEqual((await other.command({"type":"state"}))["model"], expected)
        await gui.command({"type":"model_default","scope":"workspace","name":None})
        self.assertEqual((await gui.command({"type":"new"}))["model"], PRO)

    async def test_refresh_filters_media_duplicates_and_never_leaks_credentials(self):
        data = {"data":[{"id":"agnes-3.0-flash","supported_endpoint_types":["openai"]},
                        {"id":"agnes-3.0-flash"}, {"id":"agnes-3.0-pro-beta"},
                        {"id":"agnes-3.0-test::other"}, {"id":"agnes-image-2.5-flash"},
                        {"id":"agnes-video-2.5"}, {"id":"agnes-3.0-pro","supported_endpoint_types":["systemone"]}]}
        self.assertEqual(chat_ids(data), ["agnes-3.0-flash","agnes-3.0-pro-beta"])
        with patch("httpx.AsyncClient.get", new=AsyncMock(return_value=httpx.Response(200, json=data))) as get:
            models = await refresh_agnes(CredentialResolver())
            self.assertEqual(models, chat_ids(data))
            self.assertEqual(get.await_args.args[0],"https://api.agnes-ai.cn/v1/models")
        with patch("httpx.AsyncClient.get", new=AsyncMock(return_value=httpx.Response(401,text="dummy-for-model-test"))):
            with self.assertRaises(RuntimeError) as exc:
                await refresh_agnes(CredentialResolver())
            self.assertNotIn("dummy-for-model-test",str(exc.exception))
        gui = await self.launch()
        with patch("water_agent.coding_agent.models.preferences.refresh_agnes",new=AsyncMock(return_value=chat_ids(data))):
            result=await gui.command({"type":"models_refresh"})
            self.assertTrue(any(row["id"]=="agnes-3.0-pro-beta" for row in result["modelPicker"]["items"]))
        with patch("water_agent.coding_agent.models.preferences.refresh_agnes",new=AsyncMock(side_effect=RuntimeError("离线"))):
            with self.assertRaises(RuntimeError):
                await gui.command({"type":"models_refresh"})
        self.assertEqual((await gui.command({"type":"state"}))["models"],result["models"])

    async def test_favorites_manual_add_and_failed_switch_preserve_session(self):
        gui = await self.launch()
        await gui.command({"type":"model_favorite","name":PRO})
        other = await self.launch()
        self.assertIn(PRO,(await other.command({"type":"state"}))["modelPicker"]["favorites"])
        name = "anthropic::sample"
        state = await gui.command({"type":"model_add","provider":"anthropic","id":"sample"})
        self.assertIn(name,state["models"])
        with self.assertRaises((ValueError, RuntimeError)):
            await gui.command({"type":"model","name":name})
        self.assertEqual(gui.live.session.model_name,FLASH)
        self.assertFalse(gui.live.session.session_file)
        for name in ("other::private","a\nb","", " a ", "sk-secret"):
            with self.assertRaises(ValueError):
                await gui.command({"type":"model_add","provider":"agnes","id":name})

    async def test_custom_catalog_is_an_allowlist_and_thinking_keeps_compatible_levels(self):
        spec = {"provider":"agnes","api":"openai-completions","model_id":FLASH,
                "thinking_levels":["off","low","high"],"context_window":8192}
        cfg = {"models":{"small":spec, "big":{**spec,"model_id":PRO}, "plain":{**spec,"thinking_levels":[]}}}
        (self.home/"settings.json").write_text(json.dumps(cfg))
        gui = await self.launch("work","--model","small")
        data = await gui.command({"type":"state"})
        self.assertEqual(set(data["models"]),{"small","big","plain"})
        self.assertFalse(data["modelPicker"]["canAdd"])
        for command in ({"type":"model","name":PRO},{"type":"model_add","provider":"agnes","id":PRO},
                        {"type":"models_refresh"}):
            with self.assertRaises(ValueError):
                await gui.command(command)
        await gui.command({"type":"thinking","level":"high"})
        self.assertEqual((await gui.command({"type":"model","name":"big"}))["thinking"],"high")
        self.assertIsNone((await gui.command({"type":"model","name":"plain"}))["thinking"])
        await gui.command({"type":"model_default","scope":"workspace","name":"big","thinking":"low"})
        created = await gui.command({"type":"new"})
        self.assertEqual((created["model"],created["thinking"]),("big","low"))
        self.assertIsNone((await gui.command({"type":"thinking","level":None}))["thinking"])

    async def test_new_session_can_use_text_model_without_changing_image_history(self):
        gui = await self.launch("work", "--model-input", "text,image")
        gui.live.session.messages.append({"role":"user","content":[
            {"type":"image","mime_type":"image/png","data":"AA=="}]})
        picker = (await gui.command({"type":"state"}))["modelPicker"]
        self.assertTrue(next(m for m in picker["items"] if m["name"]==PRO)["blocked"])
        with self.assertRaises(ValueError):
            await gui.command({"type":"model","name":PRO})
        self.assertEqual(gui.live.session.model_name, FLASH)
        await gui.command({"type":"model_default","scope":"workspace","name":PRO})
        self.assertEqual((await gui.command({"type":"new"}))["model"],PRO)

    async def test_catalog_without_builtin_alias_and_scope_reset(self):
        cfg={"models":{"domestic":{"provider":"agnes","api":"openai-completions","model_id":PRO}}}
        (self.home / "settings.json").write_text(json.dumps(cfg))
        gui = await self.launch()
        state = await gui.command({"type":"state"})
        self.assertEqual(state["models"], ["domestic"])
        self.assertEqual(state["modelPicker"]["items"][0]["id"],PRO)
        await gui.command({"type":"model_default","scope":"global","name":"domestic"})
        state=await gui.command({"type":"model_default","scope":"global","name":None})
        self.assertIsNone(state["modelPicker"]["global"])
