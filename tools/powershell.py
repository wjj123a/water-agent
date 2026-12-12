import asyncio
import base64
import math
import os
from contextlib import suppress
from pathlib import Path


POWERSHELL_TOOL_DEFINITION = {
    "name": "powershell",
    "description": "在工作目录中执行 PowerShell 命令，返回退出码、标准输出和标准错误。",
    "parameters": {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "timeout": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": "超时时间（秒），省略时不限时。",
            },
        },
        "required": ["command"],
    },
}


def _decode_output(data: bytes) -> str:
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n").rstrip("\n")


def _format_output(stdout: bytes, stderr: bytes) -> str:
    return f"stdout:\n{_decode_output(stdout)}\nstderr:\n{_decode_output(stderr)}"


async def _kill_process_tree(process: asyncio.subprocess.Process) -> None:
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

    # taskkill 启动失败或返回非零时，至少终止 PowerShell 本身。
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()


def create_powershell_tool(cwd: str | Path):
    workspace = Path(cwd)

    async def powershell(command: str, timeout: float | None = None) -> list[dict[str, str]]:
        if timeout is not None and (
            type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
        ):
            raise ValueError("Invalid timeout: expected a positive finite number of seconds")

        if not workspace.is_dir():
            raise NotADirectoryError(f"Invalid working directory: {workspace}")

        script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n"
            "$ProgressPreference = 'SilentlyContinue'\n"
            + command
        )

        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")

        process = await asyncio.create_subprocess_exec(
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-EncodedCommand",
            encoded,
            cwd=workspace,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        output = asyncio.create_task(process.communicate())
        try:
            stdout, stderr = await asyncio.wait_for(asyncio.shield(output), timeout)
        except (TimeoutError, asyncio.CancelledError) as exc:
            await _kill_process_tree(process)
            stdout, stderr = await output
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise TimeoutError(
                f"Command timed out after {timeout} seconds\n{_format_output(stdout, stderr)}"
            ) from exc

        text = f"Exit code: {process.returncode}\n{_format_output(stdout, stderr)}"
        if process.returncode != 0:
            raise RuntimeError(text)

        return [{"type": "text", "text": text}]

    return powershell
