import asyncio
import sys
import unittest
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.tools.output_accumulator import OutputResult
from water_agent.coding_agent.tools.shell import powershell
from water_agent.coding_agent.tools.shell import runner as shell


class ShellStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_read_stream_returns_empty_result_at_immediate_eof(self):
        stream = asyncio.StreamReader()
        stream.feed_eof()
        self.assertEqual(await shell._read_stream(stream), OutputResult("", False))

    async def test_read_stream_returns_finished_result_after_multiple_chunks(self):
        data = "你好\r\n".encode()
        stream = Mock(read=AsyncMock(side_effect=[data[:1], data[1:], b""]))
        self.assertEqual(await shell._read_stream(stream), OutputResult("你好", False))

    async def test_read_stream_finishes_and_propagates_read_error(self):
        stream = Mock(read=AsyncMock(side_effect=[b"ready", OSError("pipe closed")]))
        with patch.object(shell, "OutputAccumulator") as factory:
            with self.assertRaisesRegex(OSError, "pipe closed"):
                await shell._read_stream(stream)
            factory.return_value.append.assert_called_once_with(b"ready")
            factory.return_value.finish.assert_called_once_with()

    async def test_reads_both_pipes_in_bounded_chunks_and_waits_for_exit(self):
        # 两个管道都开始读后才返回第一块，串行读取会超时。
        barrier = asyncio.Barrier(2)

        def pipe(data):
            chunks = iter((data[:1], data[1:], b""))

            async def read(n=-1):
                self.assertGreater(n, 0, "read() without a limit collects the whole stream")
                self.assertLessEqual(n, 8192)
                chunk = next(chunks)
                if len(chunk) == 1:
                    await barrier.wait()
                return chunk

            return Mock(read=read)

        process = Mock(
            stdout=pipe("你好\r\n".encode()),
            stderr=pipe(b"note\r\n"),
            wait=AsyncMock(return_value=0),
        )
        async with asyncio.timeout(3):
            result = await shell._collect_output(process)
        self.assertEqual(result, (OutputResult("你好", False), OutputResult("note", False)))
        process.wait.assert_awaited_once()


class ShellFormatStreamTests(unittest.TestCase):
    def test_untruncated_text_is_unchanged(self):
        for text in ("", "你好\nready"):
            with self.subTest(text=text):
                result = OutputResult(text=text, truncated=False)
                self.assertEqual(shell._format_stream(result), text)

    def test_truncated_text_includes_the_log_path(self):
        path = Path("temp logs") / "water-agent-demo.log"
        result = OutputResult(text="ready", truncated=True, log_path=path)
        self.assertEqual(
            shell._format_stream(result),
            f"ready\n[Output truncated. Full output: {path}]",
        )

    def test_truncated_text_includes_the_save_error(self):
        result = OutputResult(text="ready", truncated=True, error="disk full")
        self.assertEqual(
            shell._format_stream(result),
            "ready\n[Output truncated. Could not save full output: disk full]",
        )


@unittest.skipUnless(sys.platform == "win32" and which("powershell.exe"), "Requires Windows PowerShell")
class PowerShellOutputTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cwd = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("tempfile.tempdir", str(self.cwd)))
        self.run_command = powershell.create_powershell_tool(self.cwd)

    async def test_large_streams_have_separate_previews_and_complete_logs(self):
        command = (
            "[Console]::Error.WriteLine(('E' * 200000)); "
            "[Console]::WriteLine(('X' * 200000)); "
            "[Console]::WriteLine('ready'); [Console]::Error.WriteLine('note')"
        )
        result = await self.run_command(command, timeout=10)
        logs = {path.read_bytes(): path for path in self.cwd.glob("water-agent-*.log")}
        self.assertEqual(len(logs), 2)
        out = logs[b"X" * 200000 + b"\r\nready\r\n"]
        err = logs[b"E" * 200000 + b"\r\nnote\r\n"]
        self.assertEqual(result, [{"type": "text", "text": (
            f"Exit code: 0\nstdout:\nready\n[Output truncated. Full output: {out}]\n"
            f"stderr:\nnote\n[Output truncated. Full output: {err}]"
        )}])

    async def test_save_failure_preserves_tail_and_nonzero_exit_code(self):
        command = (
            "[Console]::WriteLine('ready'); "
            "[Console]::Error.WriteLine(('E' * 60000)); "
            "[Console]::Error.WriteLine('note'); exit 7"
        )
        with patch("tempfile.NamedTemporaryFile", side_effect=OSError("disk full")):
            with self.assertRaises(RuntimeError) as caught:
                await self.run_command(command, timeout=10)
        self.assertEqual(str(caught.exception), (
            "Exit code: 7\nstdout:\nready\nstderr:\nnote\n"
            "[Output truncated. Could not save full output: disk full]"
        ))

    async def test_timeout_includes_partial_log_and_short_stderr(self):
        command = (
            "[Console]::WriteLine(('X' * 60000)); [Console]::WriteLine('ready'); "
            "[Console]::Error.WriteLine('note'); Start-Sleep -Seconds 30"
        )
        async with asyncio.timeout(10):
            with self.assertRaises(TimeoutError) as caught:
                await self.run_command(command, timeout=2)
        logs = list(self.cwd.glob("water-agent-*.log"))
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0].read_bytes(), b"X" * 60000 + b"\r\nready\r\n")
        self.assertEqual(str(caught.exception), (
            "Command timed out after 2 seconds\nstdout:\nready\n"
            f"[Output truncated. Full output: {logs[0]}]\nstderr:\nnote"
        ))
