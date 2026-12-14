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

from water_agent.coding_agent.main import main
from water_agent.coding_agent.modes.rpc_mode import run_rpc_mode
from water_agent.coding_agent.session.session import AgentSession


def answer(value):
    return {"role": "assistant", "stop_reason": "stop", "content": [{"type": "text", "text": value}]}


class RpcTests(unittest.IsolatedAsyncioTestCase):
    def start(self, model, *, stream=False):
        self.lines = asyncio.Queue()
        self.rows = []
        self.errors = []
        self.changed = asyncio.Event()
        self.session = AgentSession(model, {}, model_name="demo")

        def write(line):
            self.assertTrue(line.endswith("\n"))
            self.assertEqual(line.count("\n"), 1)
            self.rows.append(json.loads(line))
            self.changed.set()

        self.task = asyncio.create_task(run_rpc_mode(
            self.session, session_id="s1", stream=stream, read_line=self.lines.get,
            write=write, write_error=self.errors.append,
        ))
        self.addAsyncCleanup(self.stop)

    async def stop(self):
        if not self.task.done():
            self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    def send(self, kind, request_id, **fields):
        self.lines.put_nowait(json.dumps({"type": kind, "id": request_id, **fields}) + "\n")

    async def wait(self, kind, *, request_id=None, count=1):
        async with asyncio.timeout(3):
            while True:
                matches = [r for r in self.rows if r["type"] == kind and
                           (request_id is None or r.get("id") == request_id)]
                if len(matches) >= count:
                    return matches[count - 1]
                self.changed.clear()
                await self.changed.wait()

    async def finish(self):
        self.lines.put_nowait(b"")
        self.assertEqual(await asyncio.wait_for(self.task, 3), 0)

    async def test_accept_before_stream_and_reuse_history_until_eof(self):
        seen = []
        async def model(history, *, on_text_delta):
            seen.append(history.copy())
            on_text_delta("好\n")
            return answer("好\n")

        self.start(model, stream=True)
        self.send("prompt", "1", message="第一问")
        await self.wait("agent_settled")
        self.send("prompt", "2", message="第二问")
        await self.finish()
        sequence = ["response", "agent_start", "turn_start", "message_start", "text_delta", "message_update",
                    "message_end", "turn_end", "agent_end", "agent_settled"]
        self.assertEqual([r["type"] for r in self.rows], sequence * 2)
        self.assertEqual(self.rows[0], {"type": "response", "command": "prompt", "id": "1",
                                        "success": True, "data": {"disposition": "started"}})
        self.assertEqual(self.rows[len(sequence)]["id"], "2")
        self.assertEqual(self.rows[-2]["text"], "好\n")
        self.assertEqual([m["role"] for m in seen[1]], ["user", "assistant", "user"])
        self.assertFalse(self.errors)

    async def test_get_state_busy_abort_then_reuse(self):
        entered, cleaned = asyncio.Event(), asyncio.Event()
        async def model(history):
            if not entered.is_set():
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleaned.set()
            return answer("已恢复")

        self.start(model)
        self.send("prompt", "p", message="问题")
        await asyncio.wait_for(entered.wait(), 2)
        self.send("get_state", "s")
        self.send("prompt", "dup", message="不能直接并发")
        self.send("abort", "a")
        self.assertTrue((await self.wait("response", request_id="a"))["success"])
        self.assertTrue(cleaned.is_set())
        state = (await self.wait("response", request_id="s"))["data"]
        self.assertTrue(state["isStreaming"])
        self.assertEqual((state["sessionId"], state["model"]), ("s1", "demo"))
        self.assertFalse((await self.wait("response", request_id="dup"))["success"])
        self.assertTrue((await self.wait("agent_settled"))["aborted"])
        self.assertEqual((await self.wait("agent_end"))["stop_reason"], "aborted")
        self.send("prompt", "p2", message="再试")
        await self.finish()
        self.assertEqual(self.rows[-2]["text"], "已恢复")
        self.assertEqual(len(self.session.messages), 2)

    async def test_steer_and_follow_up_are_delivered_in_order(self):
        release = asyncio.Event()
        calls = []
        async def model(history):
            calls.append(history[-1]["content"][0]["text"])
            await release.wait()
            return answer("好")

        self.start(model)
        self.send("prompt", "p", message="原问题")
        self.send("steer", "s", message="引导")
        self.send("follow_up", "f", message="后续")
        self.send("prompt", "q", message="最后", streamingBehavior="followUp")
        for request_id in ("s", "f", "q"):
            self.assertEqual((await self.wait("response", request_id=request_id))["data"]["disposition"], "queued")
        release.set()
        await self.finish()
        self.assertEqual(calls, ["原问题", "引导", "后续", "最后"])
        self.assertEqual(sum(row["type"] == "agent_end" for row in self.rows), 1)

    async def test_invalid_commands_do_not_stop_reader(self):
        model = AsyncMock()
        self.start(model)
        for line in (b"bad\n", b"[]\n", b"\xff\n", b'{"type":"get_state","id":NaN}\n',
                     b'{"type":"get_state","id":2}\n', b'{"id":"missing"}\n'):
            self.lines.put_nowait(line)
        self.send("unknown", "u")
        self.send("prompt", "e", message="  ")
        self.send("steer", "s", message="空闲")
        self.lines.put_nowait(b'{"type":"get_state"}\r\n')
        await self.finish()
        self.assertEqual(len(self.rows), 10)
        self.assertTrue(all(r["type"] == "response" and not r["success"] for r in self.rows[:-1]))
        self.assertEqual(self.rows[0]["command"], "parse")
        self.assertEqual(self.rows[6]["id"], "u")
        self.assertTrue(self.rows[-1]["success"])
        self.assertNotIn("id", self.rows[-1])
        model.assert_not_awaited()

    async def test_failed_agent_run_is_not_a_second_command_response(self):
        error = {"role": "assistant", "content": [], "stop_reason": "error", "error_message": "内部诊断"}
        self.start(AsyncMock(side_effect=[error, answer("恢复")]))
        self.send("prompt", "fail", message="失败")
        await self.wait("agent_settled")
        self.send("prompt", "ok", message="重试")
        await self.finish()
        self.assertEqual(sum(r.get("id") == "fail" for r in self.rows), 1)
        self.assertFalse((await self.wait("agent_end"))["ok"])
        self.assertNotIn("内部诊断", str(self.rows))
        self.assertIn("内部诊断", "".join(self.errors))
        self.assertTrue(self.rows[-2]["ok"])

    async def test_unexpected_provider_exception_does_not_stop_rpc(self):
        self.start(AsyncMock(side_effect=[IndexError("missing choice"), answer("正常")]))
        self.send("prompt", "bad", message="测试")
        await self.wait("agent_settled")
        self.send("prompt", "good", message="再试")
        await self.finish()
        self.assertFalse((await self.wait("agent_end"))["ok"])
        self.assertEqual(self.rows[-2]["text"], "正常")

    async def test_get_state_reports_automatic_compaction(self):
        self.start(AsyncMock())
        release = asyncio.Event()

        async def compacting(message, *, on_event, stream_text):
            on_event({"type": "auto_compaction_start", "tokens_before": 900})
            await release.wait()
            on_event({"type": "auto_compaction_end", "node_id": "c1"})
            return [answer("完成")]

        self.session.prompt = compacting
        self.send("prompt", "p", message="继续")
        await self.wait("auto_compaction_start")
        self.send("get_state", "busy")
        self.assertTrue((await self.wait("response", request_id="busy"))["data"]["isCompacting"])
        release.set()
        await self.wait("agent_settled")
        self.send("get_state", "idle")
        await self.finish()
        self.assertFalse((await self.wait("response", request_id="idle"))["data"]["isCompacting"])

    async def test_compact_is_correlated_and_cancellable(self):
        self.start(AsyncMock())
        self.session.compact = AsyncMock(return_value="c1")
        self.send("compact", "c", keepRecentTokens=5, customInstructions="保留路径")
        result = await self.wait("response", request_id="c")
        self.assertEqual(result["data"]["nodeId"], "c1")
        self.session.compact.assert_awaited_once_with(keep_recent_tokens=5, custom_instructions="保留路径")

        async def wait_for_cancel(**options):
            await asyncio.Event().wait()

        self.session.compact = AsyncMock(side_effect=wait_for_cancel)
        self.send("compact", "c2")
        self.send("get_state", "s")
        self.assertTrue((await self.wait("response", request_id="s"))["data"]["isCompacting"])
        self.send("abort", "a")
        await self.finish()
        self.assertFalse((await self.wait("response", request_id="c2"))["success"])
        self.assertTrue((await self.wait("response", request_id="a"))["success"])


class RpcCliTests(unittest.TestCase):
    def test_cli_one_client_multiple_commands_and_no_prompt_header(self):
        message = SimpleNamespace(content="回复", tool_calls=[])
        create = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        factory = Mock(return_value=client)
        lines = '{"id":"1","type":"get_state"}\n{"type":"prompt","id":"2","message":"你好\u2028世界"}\n'
        with TemporaryDirectory() as root, patch.object(Path, "home", return_value=Path(root)), \
                patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True), \
                patch.object(sys, "stdin", io.StringIO(lines)), redirect_stdout(io.StringIO()) as out, \
                redirect_stderr(io.StringIO()) as err:
            code = main(["--mode", "rpc", "--model", "demo", "--no-stream", "--no-tools", "--cwd", root,
                         "--session-dir", "logs"], client_factory=factory)
            rows = [json.loads(line) for line in out.getvalue().splitlines()]
            path, = (Path(root) / "logs").glob("*.jsonl")
            self.assertEqual(rows[0]["data"]["sessionId"], json.loads(path.read_bytes().splitlines()[0])["id"])
        self.assertEqual((code, err.getvalue()), (0, ""))
        self.assertEqual(rows[0]["type"], "response")
        self.assertEqual(rows[-1]["type"], "agent_settled")
        self.assertEqual(create.await_args.kwargs["messages"][-1]["content"], "你好\u2028世界")
        factory.assert_called_once()
        client.close.assert_awaited_once()

    def test_rejects_competing_input_modes_before_client_creation(self):
        for extra in (["hi"], ["@demo.txt"], ["--interactive"], ["--resume"], ["--print"]):
            factory = Mock()
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                main(["--mode", "rpc", *extra], client_factory=factory)
            self.assertEqual(caught.exception.code, 2)
            factory.assert_not_called()
