import asyncio
from pathlib import Path

READ_TOOL_DEFINITION = {
    "name": "read",
    "description": "读取 UTF-8 文本文件。",
    "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
}


def create_read_tool(cwd):
    workspace = Path(cwd)

    async def read(path):
        file_path = workspace / path
        text = await asyncio.to_thread(file_path.read_text, encoding="utf-8")
        return [
            {
                "type": "text",
                "text": text,
            }
        ]

    return read
