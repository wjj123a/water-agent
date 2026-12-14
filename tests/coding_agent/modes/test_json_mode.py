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
from water_agent.coding_agent.modes.json_mode import JsonEventWriter, run_json_mode


def response(text, *, reason="stop", calls=None):
    message = SimpleNamespace(content=text, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=reason)])


def chunk(value, reason=None):
    delta = SimpleNamespace(content=value, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=reason)])


class JsonModeTests(unittest.IsolatedAsyncioTestCase):
    def test_unicode_and_line_breaks_stay_in_one_record(self):
        out = []
        writer = JsonEventWriter(out.append)
        event = {"type": "text_delta", "delta": '中文\r\n"🌧"\u2028\u2029\x85'}
        writer(event)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].count("\n"), 1)
        self.assertTrue(out[0].endswith("\n"))
        self.assertEqual(json.loads(out[0]), event)
        with self.assertRaises(ValueError):
            writer({"type": "invalid", "value": float("nan")})
        self.assertEqual(len(out), 1)

    async def test_lifecycle_is_live_and_does_not_dump_history(self):
        out, err = [], []
        header = {"type": "session", "id": "s1"}
        events = [{"type": "context_overflow"}, {"type": "auto_compaction_start", "tokens_before": 90},
                  {"type": "auto_compaction_end", "node_id": "c1"}, {"type": "message_end"}]

        async def submit(*, on_event):
            self.assertEqual(list(map(json.loads, out)), [header, {"type": "agent_start"}])
            for event in events:
                on_event(event)
                self.assertEqual(json.loads(out[-1]), event)
            return [
                {"role": "system", "content": [{"type": "text", "text": "private"}]},
                {"role": "assistant", "stop_reason": "stop",
                 "content": [{"type": "text", "text": "你"}, {"type": "text", "text": "好"}]},
            ]

        status = await run_json_mode(submit, session_header=header, write=out.append, write_error=err.append)
        self.assertEqual((status, err), (0, []))
        self.assertNotIn("private", "".join(out))
        self.assertEqual(json.loads(out[-1]), {"type": "agent_end", "ok": True, "stop_reason": "stop", "text": "你好"})

    async def test_exception_and_missing_reply_end_with_failure(self):
        for submit in (AsyncMock(side_effect=RuntimeError("任务失败")), AsyncMock(return_value=[])):
            out, err = [], []
            status = await run_json_mode(submit, session_header={"type": "session"},
                                         write=out.append, write_error=err.append)
            self.assertEqual(status, 1)
            self.assertTrue(err)
            self.assertEqual([json.loads(line)["type"] for line in out], ["session", "agent_start", "agent_end"])
            self.assertFalse(json.loads(out[-1])["ok"])

    async def test_cancel_emits_one_terminal_event_and_propagates(self):
        out = []
        with self.assertRaises(asyncio.CancelledError):
            await run_json_mode(AsyncMock(side_effect=asyncio.CancelledError()),
                                session_header={"type": "session"}, write=out.append)
        self.assertEqual(len(out), 3)
        self.assertEqual(json.loads(out[-1]), {"type": "agent_end", "ok": False, "stop_reason": "aborted", "text": ""})


class JsonCliTests(unittest.TestCase):
    def setUp(self):
        self.cwd = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.cwd))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True))
        self.logs = self.cwd / "logs"

    def invoke(self, args, *responses, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        create = AsyncMock(side_effect=responses)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        argv = ["--mode", "json", "--model", "demo", "--cwd", str(self.cwd), "-nc", *args]
        with patch.object(sys, "stdin", io.StringIO(stdin)), redirect_stdout(out), redirect_stderr(err):
            code = main(argv, client_factory=Mock(return_value=client))
        client.close.assert_awaited_once()
        self.assertTrue(out.getvalue().endswith("\n"))
        rows = [json.loads(line) for line in out.getvalue().split("\n")[:-1]]
        self.assertEqual([r["type"] for r in rows[:2]], ["session", "agent_start"])
        self.assertEqual(rows[-1]["type"], "agent_end")
        return code, rows, err.getvalue(), [c.kwargs for c in create.await_args_list]

    def test_streaming_stdin_and_usage_without_session_file(self):
        async def stream():
            yield chunk("你好\n")
            yield chunk("世界", "stop")
            yield SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=8, completion_tokens=4, total_tokens=12))

        code, rows, err, requests = self.invoke(["--no-session", "--no-tools"], stream(), stdin="测试\n")
        self.assertEqual((code, err), (0, ""))
        self.assertTrue(requests[0]["stream"])
        self.assertEqual(requests[0]["messages"][-1]["content"], "测试\n")
        self.assertEqual([r["type"] for r in rows[2:]], [
            "turn_start", "message_start", "text_delta", "message_update", "text_delta", "message_update",
            "message_end", "turn_end", "agent_end",
        ])
        self.assertEqual(rows[-1]["text"], "你好\n世界")
        self.assertEqual(rows[-1]["usage"]["total_tokens"], 12)
        self.assertFalse(list(self.cwd.rglob("*.jsonl")))

    def test_non_stream_tool_status_and_header_survive_continue(self):
        (self.cwd / "a.txt").write_text("private tool result", encoding="utf-8")
        call = SimpleNamespace(id="r", function=SimpleNamespace(name="read", arguments='{"path":"a.txt"}'))
        args = ["--no-stream", "--tools", "read", "--session-dir", str(self.logs)]
        code, rows, err, requests = self.invoke([*args, "读文件"], response(None, reason="tool_calls", calls=[call]),
                                               response("完成"))
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn("stream", requests[0])
        self.assertEqual(requests[1]["messages"][-1]["content"], "private tool result")
        self.assertNotIn("private tool result", str(rows))
        self.assertEqual([r["type"] for r in rows[2:-1]], [
            "turn_start", "message_start", "message_update", "message_end", "tool_execution_start",
            "tool_execution_end", "turn_end", "turn_start", "message_start", "message_update", "message_end", "turn_end",
        ])
        start, end = [r for r in rows if r["type"].startswith("tool_execution_")]
        self.assertEqual(start["tool_call_id"], "r")
        self.assertFalse(end["is_error"])
        self.assertEqual(rows[-1]["text"], "完成")
        path, = self.logs.glob("*.jsonl")
        self.assertEqual(rows[0], json.loads(path.read_bytes().splitlines()[0]))
        _, second, _, _ = self.invoke([*args, "--continue", "继续"], response("好"))
        self.assertEqual(second[0], rows[0])

    def test_truncation_and_stream_error_have_terminal_record_and_separate_diagnostics(self):
        async def broken():
            yield chunk("部分")
            raise ConnectionError("内部诊断")

        for flags, reply, reason, diagnostic in [
            (["--no-stream"], response("部分", reason="length"), "length", "截断"),
            ([], broken(), "error", "内部诊断"),
        ]:
            with self.subTest(reason=reason):
                code, rows, err, _ = self.invoke(["--no-session", "问题", *flags], reply)
                self.assertEqual(code, 1)
                self.assertIn(diagnostic, err)
                self.assertNotIn(diagnostic, str(rows))
                self.assertEqual(rows[-1], {"type": "agent_end", "ok": False, "stop_reason": reason, "text": "部分"})

    def test_budget_rejection_does_not_create_session(self):
        code, rows, err, requests = self.invoke(["--context-window", "1", "--no-tools", "过长输入"])
        self.assertEqual((code, requests), (1, []))
        self.assertIn("预算", err)
        self.assertFalse(rows[-1]["ok"])
        self.assertFalse(list(self.cwd.rglob("*.jsonl")))

    def test_json_and_interactive_are_mutually_exclusive(self):
        factory = Mock()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main(["--mode", "json", "--interactive"], client_factory=factory)
        self.assertEqual(error.exception.code, 2)
        factory.assert_not_called()
