import asyncio
from heapq import nsmallest
from pathlib import Path

from water_agent.coding_agent.tools.truncate import (
    DEFAULT_MAX_BYTES,
    format_listing,
    truncate_head,
    validate_positive_int,
)

DEFAULT_LIMIT = 500


LS_TOOL_DEFINITION = {
    "name": "ls",
    "description": f"列出目录内容，默认最多 {DEFAULT_LIMIT} 项，正文最多 {DEFAULT_MAX_BYTES // 1024} KiB。",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "limit": {"type": "number", "description": "最多返回的目录条目数，正整数。"},
        },
    },
}


def create_ls_tool(cwd: str | Path):
    workspace = Path(cwd)

    def list_directory(directory: Path, limit: int) -> str:
        validate_positive_int("limit", limit)
        # 多保留一项，供 truncate_head 区分恰好读完和超限。
        entries = nsmallest(
            limit + 1,
            directory.iterdir(),
            key=lambda entry: (entry.name.casefold(), entry.name),
        )
        lines = (
            f"{entry.name}/" if entry.is_dir() else entry.name
            for entry in entries
        )
        result = truncate_head(lines, limit=limit)
        return format_listing(result, unit="entries", empty="(empty directory)")

    async def ls(path: str = ".", limit: int = DEFAULT_LIMIT) -> list[dict[str, str]]:
        directory = workspace / path
        text = await asyncio.to_thread(list_directory, directory, limit)
        return [{"type": "text", "text": text}]

    return ls
