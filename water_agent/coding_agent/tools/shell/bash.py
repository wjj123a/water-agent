import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

from water_agent.coding_agent.tools.shell.runner import run_shell, validate_shell_request

BASH_TOOL_DEFINITION = {
    "name": "bash",
    "description": "在工作目录中执行 Bash 命令，返回退出码、标准输出和标准错误。每路保留末尾 2000 行或 50 KiB，截断时提供完整日志路径。",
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


def _find_git_bash() -> Path | None:
    for name in ("ProgramFiles", "ProgramFiles(x86)"):
        root = os.environ.get(name)
        if root:
            candidate = Path(root) / "Git" / "bin" / "bash.exe"
            if candidate.is_file():
                return candidate

    git = shutil.which("git.exe")
    if git is None:
        return None

    try:
        result = subprocess.run(
            [git, "var", "GIT_SHELL_PATH"],
            env=os.environ.copy(),
            capture_output=True,
            encoding="utf-8",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return None
    if result.returncode != 0:
        return None

    sh = Path(result.stdout.strip())
    if not sh.is_absolute() or not sh.match("usr/bin/sh.exe"):
        return None
    candidate = sh.parents[2] / "bin" / "bash.exe"
    return candidate if candidate.is_file() else None


def resolve_bash_path(shell_path: str | Path | None = None) -> Path:
    if shell_path is not None:
        path = Path(shell_path)
        if not path.is_file():
            raise FileNotFoundError(f"Custom shell path not found: {path}")
        return path.absolute()

    if sys.platform == "win32":
        git_bash = _find_git_bash()
        if git_bash is not None:
            return git_bash
        name = "bash.exe"
    else:
        path = Path("/bin/bash")
        if path.is_file():
            return path
        name = "bash"

    found = shutil.which(name)
    if found:
        return Path(found).absolute()
    raise FileNotFoundError("No bash shell found")


def create_bash_tool(cwd: str | Path, *, shell_path: str | Path | None = None):
    workspace = Path(cwd)

    async def bash(command: str, timeout: float | None = None) -> list[dict[str, str]]:
        validate_shell_request(workspace, timeout)
        executable = await asyncio.to_thread(resolve_bash_path, shell_path)
        argv = [str(executable)]
        env = None
        input_data = None

        if sys.platform == "win32":
            root = Path(os.environ.get("SystemRoot") or r"C:\Windows")
            if executable in (root / "System32/bash.exe", root / "Sysnative/bash.exe"):
                # 旧版 WSL 启动器不接收 Windows 侧自定义环境变量。
                argv.append("-s")
                input_data = command.encode("utf-8")
            elif "windowsapps" in {part.casefold() for part in executable.parts}:
                argv.extend(["-c", command])
            else:
                # Git Bash / MSYS 的命令行解析可能截断长参数或拆分换行。
                # 通过进程专用环境传入脚本，执行前清除该变量。
                env = {**os.environ, "WATER_AGENT_BASH_COMMAND": command}
                argv.extend(["-c", 'eval -- "unset WATER_AGENT_BASH_COMMAND; ${WATER_AGENT_BASH_COMMAND?}"'])
        else:
            argv.extend(["-c", "--", command])

        return await run_shell(argv, cwd=workspace, timeout=timeout, env=env, input_data=input_data)

    return bash
