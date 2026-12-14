import asyncio
import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent import ExtensionAPI, create_agent
from water_agent.coding_agent.core.app import create_session
from water_agent.coding_agent.main import main
from water_agent.coding_agent.session.store import SessionStore

DEFINITION = {
    "name": "count_chars", "description": "统计字符数",
    "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
}


def answer(value):
    return {"role": "assistant", "stop_reason": "stop", "content": [{"type": "text", "text": value}]}


def response(value, calls=None):
    message = SimpleNamespace(content=value, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")])


def call(text):
    function = SimpleNamespace(name="count_chars", arguments=json.dumps({"text": text}))
    return response(None, [SimpleNamespace(id="r", function=function)])


class ExtensionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True))
        self.create = AsyncMock()
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)),
                                      close=AsyncMock())
        self.factory = Mock(return_value=self.client)

    def session(self, register, **options):
        return create_session("demo", cwd=self.root, client_factory=self.factory, extensions=[register], **options)

    async def test_extension_tool_is_validated_observed_and_sent_back_with_matching_id(self):
        tool = AsyncMock(return_value=[{"type": "text", "text": "2"}])
        events = []

        def register(api):
            self.assertIsInstance(api, ExtensionAPI)
            self.assertEqual(api.cwd, self.root)
            api.register_tool(DEFINITION, tool)
            api.on("tool_call", events.append)
            api.on("tool_result", events.append)
            api.on("tool_result", lambda event: {"content": [{"type": "text", "text": "共 2 个字符"}]})

        self.create.side_effect = [call("你好"), response("完成")]
        async with self.session(register, enabled_tools=["count_chars"]) as session:
            await session.prompt("统计")
        tool.assert_awaited_once_with(text="你好")
        first, second = [c.kwargs for c in self.create.await_args_list]
        self.assertEqual(first["tools"], [{"type": "function", "function": DEFINITION}])
        self.assertEqual(second["messages"][-1], {"role": "tool", "tool_call_id": "r", "content": "共 2 个字符"})
        self.assertEqual([e["type"] for e in events], ["tool_call", "tool_result"])
        self.assertEqual(events[0]["arguments"], {"text": "你好"})
        self.assertEqual(events[1]["content"][0]["text"], "2")
        self.assertFalse(events[1]["is_error"])
        self.client.close.assert_awaited_once()

    async def test_failed_observer_does_not_lose_tool_result_or_skip_next_observer(self):
        tool = AsyncMock(return_value=[{"type": "text", "text": "2"}])
        received = []

        def broken(event):
            event.clear()
            raise KeyError("private payload")

        def register(api):
            api.register_tool(DEFINITION, tool)
            api.on("tool_execution_end", broken)
            api.on("tool_execution_end", received.append)

        self.create.side_effect = [call("你好"), response("完成")]
        with redirect_stderr(io.StringIO()) as errors:
            async with self.session(register) as session:
                await session.prompt("统计")
                self.assertEqual(session.messages[2]["content"][0]["text"], "2")
        tool.assert_awaited_once_with(text="你好")
        self.assertEqual(received[0]["tool_call_id"], "r")
        self.assertIn("tool_execution_end", errors.getvalue())
        self.assertNotIn("private payload", errors.getvalue())

    async def test_command_failure_leaves_session_ready_for_next_command(self):
        def register(api):
            api.register_command("broken", Mock(side_effect=KeyError("bad input")))
            api.register_command("echo", str)

        async with self.session(register) as session:
            with self.assertRaisesRegex(RuntimeError, "/broken"):
                await session.prompt("/broken")
            result = await session.prompt("/echo OK")
            self.assertEqual(result[-1]["content"][0]["text"], "OK")
            self.assertEqual(session.messages, [])
        self.create.assert_not_awaited()

    async def test_block_and_bad_arguments_never_execute(self):
        tool = AsyncMock()
        results = []
        def register(api):
            api.register_tool(DEFINITION, tool)
            api.on("tool_call", lambda event: {"block": True, "reason": "禁止执行"})
            api.on("tool_result", results.append)

        self.create.side_effect = [call("abc"), call(12), response("停止")]
        async with self.session(register) as session:
            await session.prompt("运行")
        tool.assert_not_awaited()
        self.assertIn("禁止执行", results[0]["content"][0]["text"])
        self.assertIn("must be a string", results[1]["content"][0]["text"])
        self.assertTrue(all(e["is_error"] for e in results))

    async def test_disabled_tools_are_not_available_to_model_or_executor(self):
        tool = AsyncMock()
        self.create.side_effect = [call("abc"), response("未执行")]
        async with self.session(lambda api: api.register_tool(DEFINITION, tool), enabled_tools=[]) as session:
            history = await session.prompt("统计")
        self.assertNotIn("tools", self.create.await_args_list[0].kwargs)
        self.assertTrue(history[2]["is_error"])
        tool.assert_not_awaited()

    async def test_sdk_local_command_does_not_touch_model_or_history(self):
        async def handler(args):
            return f"收到 {args}"
        def register(api):
            api.register_command("hello", handler)
        events = []
        async with create_agent("demo", cwd=self.root, client_factory=self.factory, extensions=[register]) as agent:
            agent.subscribe(events.append)
            result = await agent.prompt("/hello 张 三")
            self.assertEqual(result.text, "收到 张 三")
            self.assertEqual(agent.messages, [])
            self.assertIsNone(agent.session_file)
        self.assertEqual([e["delta"] for e in events if e["type"] == "text_delta"], ["收到 张 三"])
        self.assertEqual([e["type"] for e in events], [
            "agent_start", "message_start", "text_delta", "message_update", "message_end", "agent_end",
        ])
        self.create.assert_not_awaited()

    async def test_custom_provider_no_openai_credentials_and_close(self):
        model = AsyncMock(return_value=answer("本地"))
        model.aclose = AsyncMock()
        factory = Mock(return_value=model)
        def register(api):
            api.register_provider("local", factory)
        with patch.dict(os.environ, {}, clear=True):
            async with create_agent("local::tiny", cwd=self.root, persist=False, extensions=[register],
                                    client_factory=self.factory) as agent:
                self.assertEqual((await agent.prompt("你好")).text, "本地")
                await agent.prompt("继续")
        factory.assert_called_once_with("tiny", [])
        model.aclose.assert_awaited_once()
        self.factory.assert_not_called()

    async def test_switch_releases_old_session_resources_and_close_runs_once(self):
        log = []
        def register(api):
            def opened(event):
                log.append("open " + event["reason"])
                return lambda: log.append("release")
            api.on("session_start", opened)
            api.on("session_shutdown", lambda event: log.append("shutdown " + event["reason"]))
            api.on_close(lambda: log.append("closed"))

        store = SessionStore.create(self.root / "demo.jsonl", cwd=self.root)
        first = store.append_message({"role": "user", "content": [{"type": "text", "text": "你好"}]})
        second = store.append_message(answer("好"))
        async with self.session(register, initial_store=store) as session:
            session.branch(first)
            session.fork(second)
            session.reset()
        self.assertEqual(log, [
            "open resume", "shutdown branch", "release", "open branch",
            "shutdown fork", "release", "open fork", "shutdown new", "release", "open new",
            "shutdown close", "release", "closed",
        ])

    async def test_duplicate_names_fail_and_cleanup_runs_when_loading_fails(self):
        for name in ("model", "hello"):
            cleanup = Mock()
            def register(api):
                api.on_close(cleanup)
                api.register_command("hello", str)
                api.register_command(name, str)
            with self.subTest(name=name), self.assertRaises(ValueError):
                async with self.session(register):
                    self.fail("重名命令不能注册")
            cleanup.assert_called_once_with()
        with self.assertRaises(ValueError):
            async with self.session(lambda api: api.register_tool({**DEFINITION, "name": "read"}, AsyncMock())):
                self.fail("禁止覆盖内置工具")

    async def test_unsubscribe_and_cancellation_close_resources(self):
        events = []
        release = Mock()
        def register(api):
            unsubscribe = api.on("session_start", events.append)
            unsubscribe()
            unsubscribe()
            api.on("session_start", lambda event: release)
            api.on("agent_start", events.append)
            api.on("agent_end", events.append)

        self.create.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            async with self.session(register) as session:
                await session.prompt("取消")
        self.assertEqual([e["type"] for e in events], ["agent_start", "agent_end"])
        self.assertEqual(events[-1]["stop_reason"], "aborted")
        release.assert_called_once_with()
        self.client.close.assert_awaited_once()


class ExtensionCliTests(unittest.TestCase):
    def test_explicit_file_loads_for_json_and_does_not_leak_to_next_session(self):
        with TemporaryDirectory() as root, patch.object(Path, "home", return_value=Path(root)), \
                patch.dict(os.environ, {}, clear=True):
            path = Path(root) / "plugin.py"
            path.write_text(
                'from water_agent import ExtensionAPI\n'
                'def register(api: ExtensionAPI):\n'
                '    api.register_command("greet", lambda args: "你好 " + args)\n'
                '    api.register_provider("local", lambda name, tools: lambda messages: None)\n',
                encoding="utf-8")
            args = ["--cwd", root, "--mode", "json", "--model", "local::demo", "--no-session", "-nc", "/greet 小明"]
            factory = Mock()
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["-e", "plugin.py", *args], client_factory=factory), 0)
            self.assertEqual(json.loads(output.getvalue().splitlines()[-1])["text"], "你好 小明")
            with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
                self.assertEqual(main(args, client_factory=factory), 1)
            self.assertIn("local", err.getvalue())
            factory.assert_not_called()

    def test_invalid_extension_fails_before_model_request(self):
        with TemporaryDirectory() as root, patch.object(Path, "home", return_value=Path(root)):
            (Path(root) / "broken.py").write_text("value = 1\n", encoding="utf-8")
            factory = Mock()
            with redirect_stderr(io.StringIO()) as err:
                code = main(["-e", "broken.py", "--cwd", root, "--model", "demo", "hi"], client_factory=factory)
            self.assertEqual(code, 1)
            self.assertIn("register", err.getvalue())
            factory.assert_not_called()
