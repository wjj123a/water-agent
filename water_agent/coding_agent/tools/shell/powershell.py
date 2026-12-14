import base64
from pathlib import Path

from water_agent.coding_agent.tools.shell.runner import run_shell, validate_shell_request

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


def create_powershell_tool(cwd: str | Path):
    workspace = Path(cwd)

    async def powershell(command: str, timeout: float | None = None) -> list[dict[str, str]]:
        validate_shell_request(workspace, timeout)
        script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n"
            "$ProgressPreference = 'SilentlyContinue'\n"
            + command
        )
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        argv = ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]
        return await run_shell(argv, cwd=workspace, timeout=timeout)

    return powershell
