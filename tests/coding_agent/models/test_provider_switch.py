import asyncio
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx

from water_agent import ModelSpec, create_agent
from water_agent.ai.auth import ApiKeyCredential, OAuthCredential
from water_agent.ai.client import AGNES_CN_BASE_URL
from water_agent.coding_agent.core.app import create_session
from water_agent.coding_agent.main import main
from water_agent.coding_agent.models import AuthStorage, CredentialResolver
from water_agent.coding_agent.modes.interactive import run_interactive

MODELS = {"first": ModelSpec("openai", "demo", "openai-completions"),
          "domestic": ModelSpec("agnes", "demo", "openai-responses"),
          "claude": ModelSpec("anthropic", "claude", "anthropic-messages"),
          "codex": ModelSpec("openai-codex", "demo", "openai-codex-responses")}


def client(**options):
    result = SimpleNamespace(message=SimpleNamespace(content="first", tool_calls=None), finish_reason="stop")
    return SimpleNamespace(close=AsyncMock(), chat=SimpleNamespace(completions=SimpleNamespace(
        create=AsyncMock(return_value=SimpleNamespace(choices=[result])))),
        responses=SimpleNamespace(create=AsyncMock(return_value={"status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "second"}]}]})))


class ProviderSwitchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "openai-secret",
                                                 "AGNES_API_KEY": "agnes-secret"}, clear=True))
        self.factory = Mock(side_effect=client)
        self.options = dict(models=MODELS, cwd=self.root, client_factory=self.factory)

    async def test_switch_and_resume_select_provider_url_key_protocol_and_keep_history(self):
        async with create_agent("first", **self.options) as agent:
            self.assertEqual((await agent.prompt("hi", stream=False)).text, "first")
            await agent.set_model("domestic")
            self.assertEqual((await agent.prompt("again", stream=False)).text, "second")
            path = agent.session_file
            before = path.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "ANTHROPIC_API_KEY"):
                await agent.set_model("claude")
            self.assertEqual(agent.model_spec, MODELS["domestic"])
            self.assertEqual(path.read_bytes(), before)
            await agent.set_model("first")
            await agent.set_model("domestic")
        async with create_agent(resume=path, **self.options) as agent:
            self.assertEqual(agent.model_spec, MODELS["domestic"])
            self.assertEqual(len(agent.messages), 4)
            self.assertEqual((await agent.prompt("resume", stream=False)).text, "second")
        self.assertEqual([c.kwargs for c in self.factory.call_args_list], [
            {"api_key": "openai-secret"}, {"api_key": "agnes-secret", "base_url": AGNES_CN_BASE_URL},
            {"api_key": "agnes-secret", "base_url": AGNES_CN_BASE_URL}])
        self.assertNotIn(b"-secret", path.read_bytes())

    async def test_legacy_provider_name_and_failed_switch_do_not_leak_credentials(self):
        async with create_session("first", base_url=AGNES_CN_BASE_URL, **self.options) as session:
            session.set_model("domestic")
            self.assertEqual(session.model_spec.provider, "agnes")
        self.assertEqual(self.factory.call_args_list[0].kwargs, {"api_key": "openai-secret"})
        async with create_session("agnes::demo", client_factory=self.factory) as session:
            self.assertEqual(session.model_spec.provider, "agnes")
            session.set_model("openai::other")
            self.assertEqual(session.model_spec.provider, "openai")

    async def test_switch_native_uses_stored_key_and_logout_disables_cached_client(self):
        auth = CredentialResolver()
        await auth.login("anthropic", read_secret=AsyncMock(return_value="stored-secret"), notify=Mock())
        requests = []
        def endpoint(request):
            requests.append(request)
            return httpx.Response(200, json={"type": "message", "stop_reason": "end_turn",
                                            "content": [{"type": "text", "text": "answer"}]})
        http = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
        with patch("water_agent.ai.providers.transport.httpx.AsyncClient", return_value=http):
            async with create_agent("first", credentials=auth, **self.options) as agent:
                await agent.set_model("claude")
                self.assertEqual((await agent.prompt("hi", stream=False)).text, "answer")
                await auth.logout("anthropic")
                result = await agent.prompt("again", stream=False)
                self.assertFalse(result.ok)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].headers["x-api-key"], "stored-secret")
        self.assertTrue(http.is_closed)

    async def test_oauth_failed_switch_is_atomic_and_new_token_is_used(self):
        store = AuthStorage()
        old = OAuthCredential("old", "refresh", 0, {"accountId": "acct"})
        await store.modify("openai-codex", AsyncMock(return_value=old))
        oauth = Mock(refresh=AsyncMock(side_effect=RuntimeError("leaked")))
        auth = CredentialResolver(store, oauth={"openai-codex": oauth})
        requests = []
        def endpoint(request):
            requests.append(request)
            return httpx.Response(200, text='data: {"type":"response.completed","response":{"status":"completed","output":[]}}\n\n')
        http = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
        with patch("water_agent.ai.providers.transport.httpx.AsyncClient", return_value=http):
            async with create_agent("first", credentials=auth, **self.options) as agent:
                with self.assertRaisesRegex(RuntimeError, "/login"):
                    await agent.set_model("codex")
                self.assertEqual(agent.model_spec, MODELS["first"])
                oauth.refresh.side_effect = None
                oauth.refresh.return_value = OAuthCredential("rotated", "new", 9000000000000, {"accountId": "acct"})
                await agent.set_model("codex")
                await agent.prompt("hello")
        self.assertEqual(requests[0].headers["authorization"], "Bearer rotated")
        self.assertEqual(requests[0].headers["chatgpt-account-id"], "acct")

    async def test_login_with_no_initial_key_logout_and_relogin(self):
        os.environ.pop("OPENAI_API_KEY")
        output = []
        lines = AsyncMock(side_effect=["/login openai", "/logout openai", "/login openai", "/exit"])
        secret = AsyncMock(side_effect=["secret-one", "secret-two"])
        async with create_session("first", allow_login=True, **self.options) as session:
            await run_interactive(session, read_line=lines, write_line=output.append, read_secret=secret)
            self.assertEqual(session.messages, [])
            self.assertEqual(await AuthStorage().read("openai"), ApiKeyCredential("secret-two"))
            await session.prompt("ok")
        self.assertEqual(self.factory.call_args.kwargs["api_key"], "secret-two")
        self.assertNotIn("secret-", str(output))

    async def test_bad_login_command_is_local_and_no_secret_in_error_history(self):
        obj = client()
        obj.chat.completions.create.side_effect = RuntimeError("bad openai-secret")
        self.factory.side_effect = None
        self.factory.return_value = obj
        output = []
        async with create_session("first", **self.options) as session:
            await run_interactive(session, read_line=AsyncMock(side_effect=[
                "/login openai do-not-send", "/logout missing", "/exit"]), write_line=output.append)
            self.assertFalse(session.messages)
            self.assertNotIn("do-not-send", str(output))
        async with create_agent("first", **self.options) as agent:
            result = await agent.prompt("hi", stream=False)
            self.assertFalse(result.ok)
            self.assertNotIn("openai-secret", str(result.error))
            self.assertNotIn(b"openai-secret", agent.session_file.read_bytes())

    async def test_login_is_not_a_prompt_or_queued_user_message(self):
        async with create_session("first", **self.options) as session:
            for send in (session.steer, session.follow_up):
                with self.assertRaises(ValueError):
                    send("/login openai never-send")
            with self.assertRaises(ValueError):
                await session.prompt("/login openai never-send")
            self.assertEqual(session.messages, [])

    async def test_replacing_stored_key_changes_the_next_openai_request(self):
        auth = CredentialResolver()
        async with create_agent("first", credentials=auth, **self.options) as agent:
            await auth.login("openai", read_secret=AsyncMock(return_value="new-key"), notify=Mock())
            await agent.prompt("one", stream=False)
            await auth.logout("openai")
            await agent.prompt("two", stream=False)
            self.assertNotIn(b"new-key", agent.session_file.read_bytes())
        self.assertEqual([c.kwargs["api_key"] for c in self.factory.call_args_list],
                         ["openai-secret", "new-key", "openai-secret"])

    async def test_stored_openai_key_cannot_follow_unrelated_endpoint(self):
        auth = CredentialResolver()
        await auth.login("openai", read_secret=AsyncMock(return_value="local"), notify=Mock())
        with self.assertRaisesRegex(RuntimeError, "base_url"):
            async with create_agent("first", credentials=auth, base_url="https://example.invalid/v1", **self.options):
                self.fail("不能向其他网关发送已保存的 OpenAI 密钥")
        self.factory.assert_not_called()

    async def test_cli_restores_qualified_model_without_a_catalog(self):
        logs = self.root / "sessions"
        def run(*args):
            argv = ["--cwd", str(self.root), "--session-dir", str(logs), "--no-tools",
                    "--no-stream", "-nc", *args]
            with patch.object(sys, "stdin", io.StringIO()), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                return main(argv, client_factory=self.factory)
        self.assertEqual(await asyncio.to_thread(run, "--model", "agnes::demo", "one"), 0)
        self.assertEqual(await asyncio.to_thread(run, "--continue", "two"), 0)
        self.assertEqual([c.kwargs["base_url"] for c in self.factory.call_args_list], [AGNES_CN_BASE_URL] * 2)
        path, = logs.glob("*.jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[1]["model_name"], "agnes::demo")
        self.assertEqual(len([r for r in rows if r["type"] == "message"]), 4)
