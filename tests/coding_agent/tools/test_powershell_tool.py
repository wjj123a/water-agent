import asyncio
import sys
import unittest
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.tools.shell import runner as shell
from water_agent.coding_agent.tools.shell.powershell import POWERSHELL_TOOL_DEFINITION, create_powershell_tool


async def run_powershell_call(cwd, command, *, requests=None, **options):
    user = {"role": "user", "content": [{"type": "text", "text": "运行工作目录中的 PowerShell 命令。"}]}
    assistant = {
        "role": "assistant",
        "content": [{
            "type": "tool_call",
            "id": "call-powershell",
            "name": "powershell",
            "arguments": {"command": command, **options},
        }],
    }
    final = {"role": "assistant", "content": [{"type": "text", "text": "命令已处理。"}]}
    replies = iter((assistant, final))
    if requests is None:
        requests = []

    async def model(messages):
        requests.append(deepcopy(messages))
        return next(replies)

    history = await run_agent([user], model, {"powershell": create_powershell_tool(cwd)})
    return history, requests


class PowerShellParameterTests(unittest.IsolatedAsyncioTestCase):
    def test_timeout_is_optional_and_measured_in_seconds(self):
        parameters = POWERSHELL_TOOL_DEFINITION["parameters"]
        self.assertEqual(parameters["required"], ["command"])
        self.assertIn("timeout", parameters["properties"])
        self.assertEqual(parameters["properties"]["timeout"]["type"], "number")

    async def test_invalid_timeout_is_rejected_before_start(self):
        with TemporaryDirectory() as directory, patch("asyncio.create_subprocess_exec") as start:
            powershell = create_powershell_tool(directory)
            for value in (0, -1, float("inf"), float("nan"), True, "2"):
                with self.subTest(timeout=value):
                    with self.assertRaisesRegex(ValueError, "timeout"):
                        await powershell(command="exit 0", timeout=value)
            start.assert_not_called()


@unittest.skipUnless(sys.platform == "win32" and which("powershell.exe"), "Requires Windows PowerShell")
class PowerShellToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_gets_stdout_stderr_and_exit_code_from_working_directory(self):
        command = (
            "$text = Get-Content -LiteralPath 'note.txt' -Encoding UTF8; "
            "[Console]::WriteLine($text); "
            "[Console]::Error.WriteLine('diagnostic')"
        )
        with TemporaryDirectory() as directory:
            cwd = Path(directory) / "project space"
            cwd.mkdir()
            (cwd / "note.txt").write_text("你好\n", encoding="utf-8")

            history, requests = await run_powershell_call(cwd, command)

        self.assertEqual(len(history), 4)
        self.assertEqual(history[2], {
            "role": "tool_result",
            "tool_call_id": "call-powershell",
            "tool_name": "powershell",
            "content": [{"type": "text", "text": "Exit code: 0\nstdout:\n你好\nstderr:\ndiagnostic"}],
            "is_error": False,
        })
        self.assertEqual(requests, [history[:1], history[:3]])

    async def test_success_can_have_empty_output(self):
        with TemporaryDirectory() as directory:
            result = await create_powershell_tool(Path(directory))(command="exit 0")

        self.assertEqual(result, [{"type": "text", "text": "Exit code: 0\nstdout:\n\nstderr:\n"}])

    async def test_agent_gets_nonzero_exit_with_both_output_streams(self):
        command = "[Console]::WriteLine('partial'); [Console]::Error.WriteLine('diagnostic'); exit 7"
        with TemporaryDirectory() as directory:
            history, requests = await run_powershell_call(Path(directory), command)

        self.assertEqual(len(history), 4)
        result = history[2]
        self.assertEqual(result["role"], "tool_result")
        self.assertEqual(result["tool_call_id"], "call-powershell")
        self.assertEqual(result["tool_name"], "powershell")
        self.assertIs(result["is_error"], True)
        self.assertIn("Exit code: 7\nstdout:\npartial\nstderr:\ndiagnostic", result["content"][0]["text"])
        self.assertEqual(requests, [history[:1], history[:3]])

    async def test_agent_reports_missing_working_directory(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory) / "missing-workspace"
            history, requests = await run_powershell_call(cwd, "exit 0")

        self.assertEqual(len(history), 4)
        result = history[2]
        self.assertEqual(result["tool_call_id"], "call-powershell")
        self.assertIs(result["is_error"], True)
        self.assertIn("missing-workspace", result["content"][0]["text"])
        self.assertEqual(requests, [history[:1], history[:3]])

    async def test_command_can_finish_before_timeout(self):
        with TemporaryDirectory() as directory:
            result = await create_powershell_tool(directory)(command="Write-Output 'ready'", timeout=10.5)

        self.assertEqual(result, [{"type": "text", "text": "Exit code: 0\nstdout:\nready\nstderr:\n"}])

    def observe_process(self):
        # Keep the real process handle so a failed test can also stop and reap it.
        started = asyncio.get_running_loop().create_future()
        spawn = asyncio.create_subprocess_exec

        async def cleanup(process):
            if process.returncode is None:
                process.kill()
                await process.wait()

        async def start(*args, **kwargs):
            process = await spawn(*args, **kwargs)
            if not started.done():
                self.addAsyncCleanup(cleanup, process)
                started.set_result(process)
            return process

        self.enterContext(patch("asyncio.create_subprocess_exec", start))
        return started

    async def test_timeout_stops_process_and_reports_partial_output_to_agent(self):
        cwd = self.enterContext(TemporaryDirectory())
        started = self.observe_process()
        command = (
            "[Console]::WriteLine('ready'); "
            "[Console]::Error.WriteLine('diagnostic'); "
            "Start-Sleep -Seconds 30"
        )
        async with asyncio.timeout(10):
            history, requests = await run_powershell_call(cwd, command, timeout=2)

        result = history[2]
        self.assertIs(result["is_error"], True)
        self.assertEqual(result["tool_call_id"], "call-powershell")
        text = result["content"][0]["text"]
        self.assertIn("Command timed out after 2 seconds", text)
        self.assertIn("stdout:\nready\nstderr:\ndiagnostic", text)
        self.assertTrue(started.done())
        self.assertIsNotNone(started.result().returncode)
        self.assertEqual(requests, [history[:1], history[:3]])

    async def test_cancelling_agent_stops_process_without_another_model_call(self):
        cwd = self.enterContext(TemporaryDirectory())
        started = self.observe_process()
        requests = []
        task = asyncio.create_task(run_powershell_call(cwd, "Start-Sleep -Seconds 30", requests=requests))
        try:
            async with asyncio.timeout(10):
                process = await started
                self.assertIsNone(process.returncode)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertIsNotNone(process.returncode, "PowerShell is still running after cancellation")
            self.assertEqual(len(requests), 1)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    @asynccontextmanager
    async def running_worker(self, **options):
        import _winapi

        cwd = Path(self.enterContext(TemporaryDirectory()))
        started = self.observe_process()
        (cwd / "worker.py").write_text(
            "import os, time\n"
            "from pathlib import Path\n"
            "Path('pid.tmp').write_text(str(os.getpid()))\n"
            "Path('pid.tmp').rename('worker.pid')\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        executable = sys.executable.replace("'", "''")
        command = f"Write-Output 'ready'; & '{executable}' worker.py"
        requests = []
        task = asyncio.create_task(run_powershell_call(cwd, command, requests=requests, **options))
        handle = None
        try:
            async with asyncio.timeout(10):
                while not (cwd / "worker.pid").exists():
                    self.assertFalse(task.done(), "PowerShell exited before worker.py started")
                    await asyncio.sleep(0.02)
            pid = int((cwd / "worker.pid").read_text())
            # Hold the original worker handle even if Windows later reuses its PID.
            process_terminate = 0x0001
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE | process_terminate, False, pid)
            yield task, requests
            self.assertIsNotNone(started.result().returncode, "PowerShell is still running")
            status = await asyncio.to_thread(_winapi.WaitForSingleObject, handle, 1000)
            self.assertEqual(status, _winapi.WAIT_OBJECT_0, "worker.py is still running")
        finally:
            if handle is not None:
                try:
                    if _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT:
                        _winapi.TerminateProcess(handle, 1)
                        await asyncio.to_thread(_winapi.WaitForSingleObject, handle, 2000)
                finally:
                    _winapi.CloseHandle(handle)
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_timeout_stops_powershell_and_its_worker(self):
        async with self.running_worker(timeout=2) as (task, requests):
            done, _ = await asyncio.wait({task}, timeout=6)
            self.assertIn(task, done, "Timeout is still waiting for the worker's pipes")
            history, _ = await task
            result = history[2]
            self.assertTrue(result["is_error"])
            self.assertEqual(result["tool_call_id"], "call-powershell")
            self.assertIn("Command timed out after 2 seconds", result["content"][0]["text"])
            self.assertIn("stdout:\nready", result["content"][0]["text"])
            self.assertEqual(requests, [history[:1], history[:3]])

    async def test_cancellation_stops_powershell_and_its_worker(self):
        async with self.running_worker() as (task, requests):
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=4)
            self.assertIn(task, done, "Cancellation is still waiting for the worker's pipes")
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(len(requests), 1)


class PowerShellCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def test_exited_process_is_not_targeted_by_pid(self):
        process = Mock(pid=4200, returncode=0)
        with patch("asyncio.create_subprocess_exec") as start:
            await shell._kill_windows_tree(process)
        start.assert_not_called()
        process.kill.assert_not_called()

    async def test_taskkill_failure_falls_back_to_stopping_powershell(self):
        for failure in ("missing", "nonzero"):
            with self.subTest(failure=failure), patch("asyncio.create_subprocess_exec") as start:
                process = Mock(pid=4200, returncode=None)
                if failure == "missing":
                    start.side_effect = FileNotFoundError("taskkill.exe")
                else:
                    start.return_value.wait.return_value = 1
                await shell._kill_windows_tree(process)
                start.assert_awaited_once()
                process.kill.assert_called_once_with()
