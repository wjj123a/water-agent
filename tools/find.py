import asyncio
from pathlib import Path


FIND_TOOL_DEFINITION = {
    "name": "find",
    "description": "按模式查找文件，返回相对于搜索目录的路径。",
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string"},
        },
        "required": ["pattern"],
    },
}


def create_find_tool(cwd):
    workspace = Path(cwd)

    def search(directory: Path, pattern: str) -> str:
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        relative_pattern = Path(pattern)
        if not pattern or relative_pattern.anchor or ".." in relative_pattern.parts:
            raise ValueError(
                "pattern must be a non-empty relative glob within the search directory"
            )

        normalized_pattern = relative_pattern.as_posix()
        glob_pattern = (
            normalized_pattern
            if "/" in normalized_pattern
            else f"**/{normalized_pattern}"
        )

        matches = sorted(
            entry.relative_to(directory).as_posix()
            for entry in directory.glob(
                glob_pattern,
                case_sensitive=normalized_pattern != normalized_pattern.lower(),
            )
            if entry.is_file()
        )
        return "\n".join(matches) or "No files found matching pattern"

    async def find(pattern, path="."):
        directory = workspace / path
        text = await asyncio.to_thread(search,directory,pattern)
        return [
            {
                "type": "text",
                "text": text,
            }
        ]

    return find
