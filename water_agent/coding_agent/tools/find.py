import asyncio
from heapq import nsmallest
from pathlib import Path

from water_agent.coding_agent.tools.truncate import (
    DEFAULT_MAX_BYTES,
    format_listing,
    truncate_head,
    validate_positive_int,
)

DEFAULT_LIMIT = 1000


FIND_TOOL_DEFINITION = {
    "name": "find",
    "description": (
        f"按模式查找文件，返回相对于搜索目录的路径。默认最多 {DEFAULT_LIMIT} 项，"
        f"正文最多 {DEFAULT_MAX_BYTES // 1024} KiB。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string"},
            "limit": {"type": "number", "description": "最多返回的文件数，正整数。"},
        },
        "required": ["pattern"],
    },
}


def create_find_tool(cwd: str | Path):
    workspace = Path(cwd)

    def search(directory: Path, pattern: str, limit: int) -> str:
        validate_positive_int("limit", limit)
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

        matches = (
            entry.relative_to(directory).as_posix()
            for entry in directory.glob(
                glob_pattern,
                case_sensitive=normalized_pattern != normalized_pattern.lower(),
            )
            if entry.is_file()
        )
        result = truncate_head(nsmallest(limit + 1, matches), limit=limit)
        return format_listing(result, unit="results", empty="No files found matching pattern")

    async def find(pattern: str, path: str = ".", limit: int = DEFAULT_LIMIT) -> list[dict[str, str]]:
        directory = workspace / path
        text = await asyncio.to_thread(search, directory, pattern, limit)
        return [{"type": "text", "text": text}]

    return find
