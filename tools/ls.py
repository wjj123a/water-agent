import asyncio
from pathlib import Path


LS_TOOL_DEFINITION = {
    "name": "ls",
    "description": "列出目录内容。",
    "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
    },
}


def create_ls_tool(cwd: str | Path):
    workspace = Path(cwd)

    def list_directory(directory: Path) -> str:
        entries = sorted(
            directory.iterdir(),
            key=lambda entry: (entry.name.casefold(), entry.name),
        )
        lines = [
            f"{entry.name}/" if entry.is_dir() else entry.name
            for entry in entries
        ]
        return "\n".join(lines) if lines else "(empty directory)"

    async def ls(path: str = ".") -> list[dict[str, str]]:
        directory = workspace / path
        text = await asyncio.to_thread(list_directory, directory)
        return [{"type": "text", "text": text}]

    return ls
