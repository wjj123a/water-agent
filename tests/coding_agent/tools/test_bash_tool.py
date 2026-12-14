import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from water_agent.coding_agent.tools.registry import create_workspace_tools
from water_agent.coding_agent.tools.shell.bash import create_bash_tool, resolve_bash_path


class BashParameterTests(unittest.IsolatedAsyncioTestCase):
    async def test_unix_command_is_one_argument(self):
        command = "printf 'hello world'\nprintf note >&2"
        with (
            tempfile.TemporaryDirectory() as cwd,
            patch("water_agent.coding_agent.tools.shell.bash.sys") as platform,
            patch("water_agent.coding_agent.tools.shell.bash.resolve_bash_path", return_value=Path("/bin/bash")),
            patch("water_agent.coding_agent.tools.shell.bash.run_shell") as run,
        ):
            platform.platform = "linux"
            await create_bash_tool(cwd)(command, timeout=3)
            run.assert_awaited_once_with(
                [str(Path("/bin/bash")), "-c", "--", command],
                cwd=Path(cwd), timeout=3, env=None, input_data=None,
            )

    @unittest.skipUnless(sys.platform == "win32", "Windows Bash launchers")
    async def test_legacy_wsl_receives_utf8_script_on_stdin(self):
        launcher = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32/bash.exe"
        command = "printf '你好'\nprintf note >&2"
        with tempfile.TemporaryDirectory() as cwd, patch("water_agent.coding_agent.tools.shell.bash.run_shell") as run:
            with patch("water_agent.coding_agent.tools.shell.bash.resolve_bash_path", return_value=launcher):
                await create_bash_tool(cwd)(command)
            run.assert_awaited_once_with(
                [str(launcher), "-s"], cwd=Path(cwd), timeout=None, env=None, input_data=command.encode(),
            )

    async def test_registration_is_lazy_and_missing_bash_is_reported_on_use(self):
        with tempfile.TemporaryDirectory() as cwd, patch(
            "water_agent.coding_agent.tools.shell.bash.resolve_bash_path", side_effect=FileNotFoundError("no bash")
        ) as resolve:
            tools, definitions = create_workspace_tools(cwd, ["bash"])
            self.assertEqual(list(tools), ["bash"])
            self.assertEqual([item["name"] for item in definitions], ["bash"])
            resolve.assert_not_called()
            with self.assertRaisesRegex(FileNotFoundError, "no bash"):
                await tools["bash"]("exit 0")

    async def test_rejects_bad_timeout_and_missing_directory_before_spawn(self):
        with tempfile.TemporaryDirectory() as cwd, patch("asyncio.create_subprocess_exec") as spawn:
            bash = create_bash_tool(cwd)
            for value in (0, -1, True, float("nan"), float("inf"), "2"):
                with self.subTest(timeout=value), self.assertRaisesRegex(ValueError, "timeout"):
                    await bash("exit 0", timeout=value)
            with self.assertRaisesRegex(NotADirectoryError, "missing"):
                await create_bash_tool(Path(cwd) / "missing")("exit 0")
            with self.assertRaisesRegex(FileNotFoundError, "missing"):
                await create_bash_tool(cwd, shell_path=Path(cwd) / "missing")("exit 0")
            spawn.assert_not_called()


class BashToolTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.shell_path = resolve_bash_path()
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc))

    def setUp(self):
        self.cwd = Path(self.enterContext(tempfile.TemporaryDirectory())) / "project space"
        self.cwd.mkdir()
        self.bash = create_bash_tool(self.cwd, shell_path=self.shell_path)

    async def test_multiline_unicode_quotes_and_long_command(self):
        (self.cwd / "中文 note").write_bytes("你好\n".encode())
        command = (
            "value='" + "x" * 12000 + "'\n"
            "cat '中文 note'\n"
            "printf '%s\\n' \"${#value}\" '中文 $HOME \"quoted\"'\n"
            "printf diagnostic >&2"
        )
        result = await self.bash(command, timeout=10)
        self.assertEqual(result, [{
            "type": "text",
            "text": 'Exit code: 0\nstdout:\n你好\n12000\n中文 $HOME "quoted"\nstderr:\ndiagnostic',
        }])

    async def test_failure_includes_exit_code_and_both_streams(self):
        with self.assertRaises(RuntimeError) as caught:
            await self.bash("printf partial; printf error >&2; exit 7")
        self.assertEqual(str(caught.exception), "Exit code: 7\nstdout:\npartial\nstderr:\nerror")

    @unittest.skipUnless(sys.platform == "win32", "Suspended process startup")
    async def test_failed_resume_does_not_start_the_command(self):
        with patch("water_agent.coding_agent.tools.shell.runner.resume_shell", side_effect=OSError("resume failed")):
            async with asyncio.timeout(5):
                with self.assertRaisesRegex(OSError, "resume failed"):
                    await self.bash("echo unexpected > ran")
        self.assertFalse((self.cwd / "ran").exists())

    async def test_large_output_logs_are_separate(self):
        with patch("tempfile.tempdir", str(self.cwd)):
            result = await self.bash(
                "printf '%060000d\\nready\\n' 0; printf '%060000d\\nnote\\n' 0 >&2", timeout=10
            )
        logs = {p.read_bytes(): p for p in self.cwd.glob("water-agent-*.log")}
        out = logs[b"0" * 60000 + b"\nready\n"]
        err = logs[b"0" * 60000 + b"\nnote\n"]
        self.assertEqual(result[0]["text"], (
            f"Exit code: 0\nstdout:\nready\n[Output truncated. Full output: {out}]\n"
            f"stderr:\nnote\n[Output truncated. Full output: {err}]"
        ))

    async def test_timeout_collects_output_and_stops_child_holding_pipes(self):
        async with asyncio.timeout(8):
            with self.assertRaises(TimeoutError) as caught:
                await self.bash("printf ready; printf note >&2; sleep 15 & wait", timeout=1.5)
        self.assertEqual(str(caught.exception), (
            "Command timed out after 1.5 seconds\nstdout:\nready\nstderr:\nnote"
        ))

    async def test_cancellation_stops_running_shell_and_child(self):
        started = asyncio.get_running_loop().create_future()
        spawn = asyncio.create_subprocess_exec

        async def observe(*args, **kwargs):
            process = await spawn(*args, **kwargs)
            if not started.done():
                started.set_result(process)
            return process

        with patch("asyncio.create_subprocess_exec", observe):
            command = (
                "sleep 15 & child=$!; "
                'if [[ -r /proc/$child/winpid ]]; then cat /proc/$child/winpid > child.pid; fi; '
                "echo ready > started; wait"
            )
            task = asyncio.create_task(self.bash(command))
            try:
                async with asyncio.timeout(8):
                    while not (self.cwd / "started").exists():
                        if task.done():
                            self.fail(f"Shell stopped early: {task.result()}")
                        await asyncio.sleep(0.02)
                    pid_file = self.cwd / "child.pid"
                    handle = None
                    if sys.platform == "win32" and pid_file.exists():
                        import _winapi

                        handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, int(pid_file.read_text()))
                        self.addCleanup(_winapi.CloseHandle, handle)
                    task.cancel()
                    done, _ = await asyncio.wait({task}, timeout=4)
                    self.assertIn(task, done, "A child process is still holding an output pipe")
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    self.assertIsNotNone(started.result().returncode)
                    if handle is not None:
                        status = await asyncio.to_thread(_winapi.WaitForSingleObject, handle, 1000)
                        self.assertEqual(status, _winapi.WAIT_OBJECT_0)
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
