import asyncio
from pathlib import Path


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
