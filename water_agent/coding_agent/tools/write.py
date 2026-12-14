from pathlib import Path

from water_agent.coding_agent.tools.file_mutation import mutate_file

WRITE_TOOL_DEFINITION = {
    "name": "write",
    "description": "创建或覆盖 UTF-8 文本文件，自动创建缺失的父目录。",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
    },
}


def create_write_tool(cwd: str | Path):
    workspace = Path(cwd)

    def write_file(target: Path, content: str) -> None:
        data = content.encode("utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    async def write(path: str, content: str) -> list[dict[str, str]]:
        target = workspace / path
        await mutate_file(target, lambda file: write_file(file, content))
        return [{"type": "text", "text": f"Successfully wrote to {path}"}]

    return write
