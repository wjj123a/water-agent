from __future__ import annotations

import asyncio
import math
import os
import signal
import sys
from contextlib import suppress
from pathlib import Path

from water_agent.agent.tools.progress import report_tool_progress
from water_agent.coding_agent.tools.output_accumulator import OutputAccumulator, OutputResult

if os.name == "nt":
    from water_agent.coding_agent.tools.shell.windows_job import CREATE_SUSPENDED, WindowsJob, resume_shell


def validate_shell_request(cwd: Path, timeout: float | None) -> None:
    if timeout is not None and (
        type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
    ):
        raise ValueError("Invalid timeout: expected a positive finite number of seconds")
    if not cwd.is_dir():
        raise NotADirectoryError(f"Invalid working directory: {cwd}")


async def _kill_windows_tree(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return

    # 先按仍存活的根进程查找子进程，避免它们继续占用输出管道。
    system_root = Path(os.environ.get("SystemRoot") or r"C:\Windows")
    taskkill = system_root / "System32" / "taskkill.exe"
    with suppress(OSError):
        cleanup = await asyncio.create_subprocess_exec(
            taskkill, "/F", "/T", "/PID", str(process.pid),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        if await cleanup.wait() == 0:
            return

    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()


async def _kill_process_tree(process: asyncio.subprocess.Process, job: WindowsJob | None) -> None:
    if sys.platform == "win32":
        if job is not None:
            with suppress(OSError):
                job.terminate()
                return
        await _kill_windows_tree(process)
    else:
        # start_new_session 让子进程独占进程组，根进程退出后仍可清理其子进程。
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


async def _read_stream(stream: asyncio.StreamReader, channel: str = "stdout") -> OutputResult:
    acc = OutputAccumulator()
    loop = asyncio.get_running_loop()
    received = reported = 0
    next_update = 0.0
    try:
        while chunk := await stream.read(8192):
            await asyncio.to_thread(acc.append, chunk)
            received += len(chunk)
            # 首块立即通知，连续输出时限制刷新频率。正文只保留在最终回执中。
            now = loop.time()
            if not reported or now >= next_update:
                report_tool_progress(f"{channel} 已接收 {received} 字节")
                reported = received
                next_update = now + 0.25
        if received != reported:
            report_tool_progress(f"{channel} 已接收 {received} 字节")
    finally:
        result = await asyncio.to_thread(acc.finish)
    return result


async def _write_input(stream: asyncio.StreamWriter, data: bytes) -> None:
    try:
        stream.write(data)
        await stream.drain()
    except (BrokenPipeError, ConnectionResetError):
        # 脚本可能在读完标准输入前主动退出。
        pass
    finally:
        stream.close()


async def _collect_output(
    process: asyncio.subprocess.Process,
    input_data: bytes | None = None,
) -> tuple[OutputResult, OutputResult]:
    assert process.stdout is not None and process.stderr is not None
    readers = (_read_stream(process.stdout, "stdout"), _read_stream(process.stderr, "stderr"))
    if input_data is None:
        stdout, stderr = await asyncio.gather(*readers)
    else:
        assert process.stdin is not None
        stdout, stderr, _ = await asyncio.gather(*readers, _write_input(process.stdin, input_data))
    await process.wait()
    return stdout, stderr


def _format_stream(result: OutputResult) -> str:
    if not result.truncated:
        return result.text

    if result.log_path is not None:
        detail = f"Full output: {result.log_path}"
    else:
        detail = f"Could not save full output: {result.error}"

    return f"{result.text}\n[Output truncated. {detail}]"


def _format_output(stdout: OutputResult, stderr: OutputResult) -> str:
    return f"stdout:\n{_format_stream(stdout)}\nstderr:\n{_format_stream(stderr)}"


async def run_shell(
    argv: list[str],
    *,
    cwd: Path,
    timeout: float | None,
    env: dict[str, str] | None = None,
    input_data: bytes | None = None,
) -> list[dict[str, str]]:
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        start_new_session=os.name == "posix",
        creationflags=CREATE_SUSPENDED if os.name == "nt" else 0,
        stdin=asyncio.subprocess.PIPE if input_data is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    # 先加入作业再运行，防止 Git Bash 启动器抢先创建持有管道的子进程。
    job = None
    if os.name == "nt":
        with suppress(OSError):
            job = WindowsJob(process.pid)

    # 超时和主动取消时仍要收完管道中的数据，并关闭日志。
    output = asyncio.create_task(_collect_output(process, input_data))
    try:
        if os.name == "nt":
            await asyncio.to_thread(resume_shell, process.pid)
        stdout, stderr = await asyncio.wait_for(asyncio.shield(output), timeout)
    except (TimeoutError, asyncio.CancelledError) as exc:
        await _kill_process_tree(process, job)
        stdout, stderr = await output
        if isinstance(exc, asyncio.CancelledError):
            # 取消后没有接收日志路径的调用方。
            for result in (stdout, stderr):
                if result.log_path is not None:
                    with suppress(OSError):
                        result.log_path.unlink()
            raise
        raise TimeoutError(
            f"Command timed out after {timeout} seconds\n{_format_output(stdout, stderr)}"
        ) from exc
    except OSError:
        await _kill_process_tree(process, job)
        await asyncio.gather(output, return_exceptions=True)
        await process.wait()
        raise
    finally:
        if job is not None:
            job.close()

    text = f"Exit code: {process.returncode}\n{_format_output(stdout, stderr)}"
    if process.returncode != 0:
        raise RuntimeError(text)

    return [{"type": "text", "text": text}]
