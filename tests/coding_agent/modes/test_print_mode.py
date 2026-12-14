import io
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.main import main
from water_agent.coding_agent.modes.print_mode import run_print_mode


def reply(*parts, reason="stop"):
    return {"role": "assistant", "stop_reason": reason,
            "content": [{"type": "text", "text": part} for part in parts]}


class PrintModeTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_final_text_is_written_once(self):
        for parts in (("你", "好"), ("你好\n",)):
            out, err = [], []
            submit = AsyncMock(return_value=[
                reply("正在读取"), {"role": "tool_result", "content": [{"type": "text", "text": "原文"}]},
                reply(*parts),
            ])
            status = await run_print_mode(submit, write=out.append, write_error=err.append)
            submit.assert_awaited_once_with(on_event=None)
            self.assertEqual((status, out, err), (0, ["你好\n"], []))

    async def test_stream_is_not_reprinted_on_truncation(self):
        async def submit(*, on_event):
            on_event({"type": "tool_execution_start", "tool_name": "read"})
            on_event({"type": "text_delta", "delta": "部分"})
            on_event({"type": "text_delta", "delta": "内容"})
            on_event({"type": "message_end"})
            return [reply("部分内容", reason="length")]

        out, err = [], []
        code = await run_print_mode(submit, stream=True, write=out.append, write_error=err.append)
        self.assertEqual((code, "".join(out)), (1, "部分内容\n"))
        self.assertIn("截断", "".join(err))

    async def test_error_aborted_filter_and_missing_final_answer(self):
        for history in ([], [{"role": "user", "content": []}],
                        [reply("未完成", reason="aborted")], [reply(reason="content_filter")],
                        [{**reply(reason="error"), "error_message": "服务不可用"}]):
            with self.subTest(history=history):
                out, err = [], []
                status = await run_print_mode(AsyncMock(return_value=history), write=out.append, write_error=err.append)
                self.assertEqual((status, out), (1, []))
                self.assertTrue(err)

    async def test_connection_failure_finishes_partial_line(self):
        async def submit(*, on_event):
            on_event({"type": "text_delta", "delta": "部分"})
            raise ConnectionError("连接断开")

        out, err = [], []
        status = await run_print_mode(submit, stream=True, write=out.append, write_error=err.append)
        self.assertEqual((status, "".join(out), err), (1, "部分\n", ["连接断开\n"]))


class PrintCliTests(unittest.TestCase):
    def setUp(self):
        self.cwd = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.cwd))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True))

    def invoke(self, args, *, reason="stop", stdin=""):
        message = SimpleNamespace(content="结果", tool_calls=[])
        choice = SimpleNamespace(message=message, finish_reason=reason)
        create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "stdin", io.StringIO(stdin)), redirect_stdout(out), redirect_stderr(err):
            code = main(["--model", "demo", "--cwd", str(self.cwd), "--no-tools", "--no-session", *args],
                        client_factory=Mock(return_value=client))
        client.close.assert_awaited_once()
        create.assert_awaited_once()
        return code, out.getvalue(), err.getvalue(), create.await_args.kwargs["messages"][-1]["content"]

    def test_explicit_and_implicit_print_modes(self):
        for flags in ([], ["-p"], ["--print"], ["--mode", "text"], ["-p", "--mode", "text"]):
            with self.subTest(flags=flags):
                self.assertEqual(self.invoke([*flags, "问题"], stdin="不额外读取"), (0, "结果\n", "", "问题"))

    def test_non_interactive_stdin_is_one_prompt(self):
        self.assertEqual(self.invoke(["-p"], stdin="第一行\n第二行\n"),
                         (0, "结果\n", "", "第一行\n第二行\n"))

    def test_truncated_reply_has_partial_stdout_and_nonzero_status(self):
        code, stdout, stderr, _ = self.invoke(["--print", "问题"], reason="length")
        self.assertEqual((code, stdout), (1, "结果\n"))
        self.assertIn("截断", stderr)

    def test_invalid_modes_and_missing_prompt_do_not_start_client(self):
        for args in (["--interactive", "-p"], ["--interactive", "--mode", "text"],
                     ["--print", "--resume"], ["-p"], ["--mode", "unknown"]):
            factory = Mock()
            with self.subTest(args=args), patch.object(sys, "stdin", io.StringIO("  \n")), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(args, client_factory=factory)
                self.assertEqual(error.exception.code, 2)
                factory.assert_not_called()
