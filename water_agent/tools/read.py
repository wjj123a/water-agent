import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

from water_agent.tools.truncate import DEFAULT_MAX_BYTES as MAX_BYTES
from water_agent.tools.truncate import truncate_head, validate_positive_int

MAX_LINES = 2000


READ_TOOL_DEFINITION = {
    "name": "read",
    "description": f"读取 UTF-8 文本文件，每次最多 {MAX_LINES} 行或 {MAX_BYTES // 1024} KiB。按提示用 offset 续读。",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "offset": {"type": "number", "description": "起始行号，正整数，默认为 1。"},
            "limit": {"type": "number", "description": "最多读取的行数，正整数。"},
        },
        "required": ["path"],
    },
}


def _page_lines(file: TextIO, limit: int) -> Iterator[str]:
    for _ in range(limit):
        # 任何超过此长度的片段都会触发字节上限，无需读完整行。
        line = file.readline(MAX_BYTES + 1)
        if not line:
            return
        yield line
    # 数量已满时，截断器只需知道还有下一行。
    if extra := file.read(1):
        yield extra


def _read_page(target: Path, offset: int, limit: int) -> str:
    validate_positive_int("offset", offset)
    validate_positive_int("limit", limit)
    limit = min(limit, MAX_LINES)
    line_no = 1

    with target.open(encoding="utf-8") as file:
        # 跳过超长行时分段读取，只有遇到换行才增加行号。
        while line_no < offset:
            chunk = file.readline(MAX_BYTES)
            if not chunk:
                raise ValueError(f"offset={offset} is beyond end of file")
            if chunk.endswith("\n"):
                line_no += 1

        page = truncate_head(_page_lines(file, limit), limit=limit, separator="")

    if page.count == 0:
        if page.reason == "bytes":
            raise ValueError(f"Line {offset} exceeds {MAX_BYTES} bytes")
        if offset > 1:
            raise ValueError(f"offset={offset} is beyond end of file")
    if page.reason:
        return page.text + f"\n[Use offset={offset + page.count} to continue.]"
    return page.text


def create_read_tool(cwd: str | Path):
    workspace = Path(cwd)

    async def read(path: str, offset: int = 1, limit: int = MAX_LINES) -> list[dict[str, str]]:
        text = await asyncio.to_thread(_read_page, workspace / path, offset, limit)
        return [{"type": "text", "text": text}]

    return read
