import asyncio
import json
import os
import sys
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import httpx

from water_agent.coding_agent.main import main
from water_agent.coding_agent.models.custom_providers import CustomProviders
from water_agent.coding_agent.modes.gui import Bridge, Desktop, page


def sample(**changes):
    return {"name":"本地服务", "baseUrl":"http://127.0.0.1:11434/v1/", "api":"openai-completions",
            "models":["sample/chat"], "apiKey":"fixture-key-001", **changes}


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"AGNES_API_KEY":"dummy-built-in","OPENAI_API_KEY":"dummy-other"}))
        self.path = self.root / ".water_agent/providers.json"
        self.store = CustomProviders(self.path)
        self.chat = AsyncMock(return_value=NS(choices=[NS(message=NS(content="回答", tool_calls=None),finish_reason="stop")]))
        self.responses = AsyncMock(return_value={"status":"completed","output":[
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"另一条回答"}]}]})
        self.factory = Mock(side_effect=lambda **kwargs: NS(
            close=AsyncMock(), chat=NS(completions=NS(create=self.chat)),responses=NS(create=self.responses)))

    async def open(self, *args, agnes=True):
        with patch("water_agent.coding_agent.modes.gui.run_gui", return_value=0) as call:
            result = main(["--gui",*(["--agnes"] if agnes else []),"--cwd",str(self.root),*args],client_factory=self.factory)
        self.assertEqual(result,0)
        live, directory, make = call.call_args.args
        await live.__aenter__()
        bridge = Bridge(asyncio.get_running_loop(),Desktop(live,directory,stream=False),make)
        self.addAsyncCleanup(bridge._close)
        return bridge

    async def test_storage_edit_and_delete(self):
        data = self.store.save(sample(),set())
        self.assertNotIn("fixture-key",str(data))
        self.assertEqual(data["baseUrl"],"http://127.0.0.1:11434/v1")
        if sys.platform=="win32":
            self.assertNotIn("fixture-key",self.path.read_text())
        self.assertEqual(self.store.connection(data["id"])[1],"fixture-key-001")
        edited = self.store.save({**data,"name":"更新","apiKey":""},set())
        self.assertEqual(edited["name"],"更新")
        self.assertEqual(self.store.connection(data["id"])[1],"fixture-key-001")
        with self.assertRaises(ValueError):
            self.store.save({**data,"baseUrl":"https://other.invalid/v1","apiKey":""},set())
        self.assertEqual(self.store.list(),[edited])
        self.store.delete(data["id"],set())
        self.assertEqual(self.store.list(),[])

    async def test_first_launch_save_only_and_explicit_default(self):
        with patch.dict(os.environ, {"AGNES_API_KEY":"","OPENAI_API_KEY":""}):
            bridge = await self.open(agnes=False)
            initial = await bridge._dispatch({"type":"state"})
            result = await bridge._dispatch({"type":"provider_save",**sample()})
            provider = result["modelPicker"]["custom"][0]
            alias = provider["id"]+"::sample/chat"
            other = await self.open(agnes=False)
            self.assertEqual((await other._dispatch({"type":"state"}))["model"],initial["model"])
            await other._dispatch({"type":"model_default","scope":"global","name":alias})
            with self.assertRaises(ValueError):
                await other._dispatch({"type":"provider_delete","id":provider["id"]})
            reopened = await self.open(agnes=False)
            self.assertEqual((await reopened._dispatch({"type":"state"}))["model"],alias)

    async def test_remove_after_continuing_a_session(self):
        bridge = await self.open()
        saved = await bridge._dispatch({"type":"provider_save",**sample()})
        provider = saved["savedProvider"]
        await bridge._dispatch({"type":"model","name":provider+"::sample/chat"})
        await bridge._dispatch({"type":"prompt","text":"第一问"})
        await bridge._hub.current.task
        other = await self.open("--continue")
        await other._dispatch({"type":"model","name":saved["model"]})
        state = await other._dispatch({"type":"provider_delete","id":provider})
        self.assertEqual(state["modelPicker"]["custom"],[])

    async def test_continue_without_flags_retains_domestic_endpoint(self):
        bridge = await self.open(agnes=False)
        await bridge._dispatch({"type":"prompt","text":"第一问"})
        await bridge._hub.current.task
        other = await self.open("--continue", agnes=False)
        self.assertEqual(other._hub.current.live.session.model_spec.provider, "agnes")
        self.assertEqual(self.factory.call_args.kwargs["api_key"], "dummy-built-in")

    async def test_real_sdk_against_loopback_only(self):
        from openai import AsyncOpenAI

        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, data):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())

            def do_GET(self):
                requests.append((self.path, self.headers.get("Authorization"), None))
                self.reply({"data":[{"id":"sample/chat"}]})

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers.get("Authorization"), data["model"]))
                self.reply({"id":"test", "object":"chat.completion", "created":1, "model":data["model"],
                            "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},
                                        "finish_reason":"stop"}]})

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.factory = AsyncOpenAI
        bridge = await self.open()
        data = sample(baseUrl=f"http://127.0.0.1:{server.server_port}/v1")
        result = await bridge._dispatch({"type":"provider_discover", **data})
        self.assertEqual(result["ids"], data["models"])
        saved = await bridge._dispatch({"type":"provider_save", **data})
        await bridge._dispatch({"type":"model","name":saved["savedProvider"]+"::sample/chat"})
        await bridge._dispatch({"type":"prompt","text":"hello"})
        await bridge._hub.current.task
        self.assertEqual(requests, [("/v1/models", "Bearer fixture-key-001", None),
                                    ("/v1/chat/completions", "Bearer fixture-key-001", "sample/chat")])
        self.assertEqual(bridge._hub.current.live.session.messages[-1]["content"], [{"type":"text","text":"ok"}])

    async def test_invalid_input_is_not_saved(self):
        bad = [sample(baseUrl=url) for url in ("http://remote.invalid","https://user:pass@host/v1",
               "https://host/?token=bad","https://host/#bad","file:///test","https://host:99999",
               "https://host\\@evil.invalid","https://host/v1/chat/completions")]
        bad.extend([sample(apiKey=""),sample(apiKey="secret\nheader"),sample(models=[]),sample(models=["a::b"]),
                    sample(name=""),sample(api="bad"),sample(id="agnes"),sample(name="fixture-key-001")])
        for data in bad:
            with self.subTest(data=data),self.assertRaises(ValueError):
                self.store.save(data,set())
        self.assertFalse(self.path.exists())

    async def test_discovery_does_not_save_or_forward_to_a_new_host(self):
        data = self.store.save(sample(),set())
        get=AsyncMock(return_value=httpx.Response(200,json={"data":[{"id":"alpha"},{"id":"alpha"},{"id":"beta"},
                                                                     {"id":"bad id"},{"id":"fixture-key-001"}]}))
        with patch("httpx.AsyncClient.get",get):
            self.assertEqual(await self.store.discover({**data,"apiKey":""}),["alpha","beta"])
            self.assertEqual(get.await_args.args[0],data["baseUrl"]+"/models")
            self.assertEqual(get.await_args.kwargs["headers"]["Authorization"],"Bearer fixture-key-001")
            with self.assertRaises(ValueError):
                await self.store.discover({**data,"baseUrl":"https://other.invalid","apiKey":""})
            self.assertEqual(get.await_count,1)
            get.return_value=httpx.Response(401,text="fixture-key-001")
            with self.assertRaises(RuntimeError) as error:
                await self.store.discover(sample())
            self.assertNotIn("fixture-key",str(error.exception))
        self.assertEqual(self.store.list(),[data])

    async def test_two_protocols_switch_restore_and_redaction(self):
        bridge=await self.open()
        chat=await bridge._dispatch({"type":"provider_save",**sample()})
        provider=chat["modelPicker"]["custom"][0]
        alias=provider["id"]+"::sample/chat"
        self.assertIn(alias,chat["models"])
        await bridge._dispatch({"type":"model","name":alias})
        self.assertEqual(self.factory.call_args.kwargs["api_key"],"fixture-key-001")
        self.assertEqual(self.factory.call_args.kwargs["base_url"],provider["baseUrl"])
        self.assertFalse(self.factory.call_args.kwargs["http_client"].follow_redirects)
        await bridge._dispatch({"type":"prompt","text":"第一问"})
        await bridge._hub.current.task
        self.assertEqual(self.chat.await_args.kwargs["model"],"sample/chat")
        self.assertNotIn("fixture-key",json.dumps(await bridge._dispatch({"type":"sync"})))
        other=await self.open("--continue", agnes=False)
        self.assertEqual((await other._dispatch({"type":"state"}))["model"],alias)
        changed=await bridge._dispatch({"type":"provider_save",**provider,"apiKey":"fixture-key-002"})
        self.assertNotIn("fixture-key",json.dumps(changed))
        await bridge._dispatch({"type":"prompt","text":"第二问"})
        await bridge._hub.current.task
        self.assertEqual(self.factory.call_args.kwargs["api_key"],"fixture-key-002")
        state=await bridge._dispatch({"type":"provider_save",**sample(name="兼容服务",api="openai-responses",
                                    baseUrl="https://example.invalid/v1",apiKey="fixture-key-003")})
        second=state["modelPicker"]["custom"][-1]["id"]+"::sample/chat"
        await bridge._dispatch({"type":"model","name":second})
        await bridge._dispatch({"type":"prompt","text":"第三问"})
        await bridge._hub.current.task
        self.assertEqual(self.responses.await_args.kwargs["model"],"sample/chat")
        self.assertEqual(self.factory.call_args.kwargs["api_key"],"fixture-key-003")
        for path in self.root.rglob("*.json*"):
            if path!=self.path:
                self.assertNotIn("fixture-key",path.read_text(encoding="utf-8"))

    async def test_active_provider_protected_across_workspaces(self):
        bridge=await self.open()
        result=await bridge._dispatch({"type":"provider_save",**sample()})
        info=result["modelPicker"]["custom"][0]
        await bridge._dispatch({"type":"model","name":info["id"]+"::sample/chat"})
        other=self.root/"next"
        other.mkdir()
        await bridge._hub.select(other)
        with self.assertRaises(ValueError):
            await bridge._dispatch({"type":"provider_delete","id":info["id"]})
        with self.assertRaises(ValueError):
            await bridge._dispatch({"type":"provider_save",**info,"models":["replacement"]})
        self.assertEqual(self.store.list(),[info])

    async def test_provider_not_offered_in_explicit_catalog(self):
        self.store.save(sample(),set())
        (self.path.parent/"settings.json").write_text(json.dumps({"models":{
            "only":{"provider":"agnes","api":"openai-completions","model_id":"demo"}}}))
        bridge=await self.open()
        state=await bridge._dispatch({"type":"state"})
        self.assertEqual(state["models"],["only"])
        self.assertFalse(state["modelPicker"]["custom"])
        with self.assertRaises(ValueError):
            await bridge._dispatch({"type":"provider_save",**sample()})

    def test_path_moves_to_composer(self):
        html=page()
        self.assertNotIn('id="workarea"',html)
        self.assertGreater(html.index('id="project"'),html.index('id="composer"'))
        self.assertIn("provider_save",html)
        self.assertIn("provider_discover",html)
