import asyncio
from pathlib import Path

MAX_LINES = 2000
MAX_BYTES = 50 * 1024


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


def _read_page(target: Path, offset: int, limit: int) -> str:
    for name, value in (("offset", offset), ("limit", limit)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    limit = min(limit, MAX_LINES)
    lines = []
    remaining = MAX_BYTES
    line_no = 1

    with target.open(encoding="utf-8") as file:
        # 跳过超长行时分段读取，只有遇到换行才增加行号。
        while line_no < offset:
            chunk = file.readline(MAX_BYTES)
            if not chunk:
                raise ValueError(f"offset={offset} is beyond end of file")
            if chunk.endswith("\n"):
                line_no += 1

        while len(lines) < limit:
            # readline 按字符计数，多读一个字符即可识别超长行。
            line = file.readline(remaining + 1)
            if not line:
                if not lines and offset > 1:
                    raise ValueError(f"offset={offset} is beyond end of file")
                return "".join(lines)

            size = len(line.encode("utf-8"))
            if size > remaining:
                if not lines:
                    raise ValueError(f"Line {line_no} exceeds {MAX_BYTES} bytes")
                break

            lines.append(line)
            remaining -= size
            line_no += 1
        else:
            # 恰好读满指定行数时，确认文件中还有内容再提示续读。
            if not file.read(1):
                return "".join(lines)

    return "".join(lines) + f"\n[Use offset={line_no} to continue.]"


def create_read_tool(cwd: str | Path):
    workspace = Path(cwd)

    async def read(path: str, offset: int = 1, limit: int = MAX_LINES) -> list[dict[str, str]]:
        text = await asyncio.to_thread(_read_page, workspace / path, offset, limit)
        return [{"type": "text", "text": text}]

    return read
