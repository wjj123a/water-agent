import asyncio
import re
from pathlib import Path


GREP_TOOL_DEFINITION = {
    "name": "grep",
    "description": "按正则表达式搜索文件内容，返回路径、行号和原文。",
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string"},
        },
        "required": ["pattern"],
    },
}


def create_grep_tool(cwd: str | Path):
    workspace = Path(cwd)

    def search(target: Path, pattern: str) -> str:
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

        matches = []
        for file_path in files:
            try:
                lines = file_path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                if is_directory:
                    continue
                raise

            relative_path = file_path.relative_to(base).as_posix()
            for line_number, line in enumerate(lines, start=1):
                if regex.search(line):
                    matches.append(f"{relative_path}:{line_number}: {line}")

        return "\n".join(matches) or "No matches found"

    async def grep(pattern: str, path: str = ".") -> list[dict[str, str]]:
        target = workspace / path
        text = await asyncio.to_thread(search, target, pattern)
        return [{"type": "text", "text": text}]

    return grep
