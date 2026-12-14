import asyncio
import re
from collections.abc import Iterator
from pathlib import Path

from water_agent.coding_agent.tools.truncate import DEFAULT_MAX_BYTES, format_listing, truncate_head

DEFAULT_LIMIT = 100


GREP_TOOL_DEFINITION = {
    "name": "grep",
    "description": (
        f"按正则表达式搜索文件内容，返回路径、行号和原文。默认最多 {DEFAULT_LIMIT} 个匹配行，"
        f"正文最多 {DEFAULT_MAX_BYTES // 1024} KiB。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string"},
            "limit": {"type": "number", "description": "最多返回的匹配行数，正整数。"},
        },
        "required": ["pattern"],
    },
}


def create_grep_tool(cwd: str | Path):
    workspace = Path(cwd)

    def iter_matches(target: Path, pattern: str) -> Iterator[str]:
        regex = re.compile(pattern)
        is_directory = target.is_dir()

        if is_directory:
            base = target
            files = sorted(
                (entry for entry in target.rglob("*") if entry.is_file()),
                key=lambda entry: entry.relative_to(base).as_posix(),
            )
        elif target.is_file():
            base = target.parent
            files = [target]
        else:
            raise FileNotFoundError(f"File or directory not found: {target}")

        for file_path in files:
            # 完整解码后才产生匹配，避免混入非 UTF-8 文件的部分内容。
            try:
                lines = file_path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                if is_directory:
                    continue
                raise

            relative_path = file_path.relative_to(base).as_posix()
            for line_number, line in enumerate(lines, start=1):
                if regex.search(line):
                    yield f"{relative_path}:{line_number}: {line}"

    def search(target: Path, pattern: str, limit: int) -> str:
        result = truncate_head(iter_matches(target, pattern), limit=limit)
        return format_listing(result, unit="matches", empty="No matches found")

    async def grep(pattern: str, path: str = ".", limit: int = DEFAULT_LIMIT) -> list[dict[str, str]]:
        target = workspace / path
        text = await asyncio.to_thread(search, target, pattern, limit)
        return [{"type": "text", "text": text}]

    return grep
