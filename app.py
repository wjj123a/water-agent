from pathlib import Path

from agent.loop import run_agent
from providers.openai_chat import OpenAIChatModel
from providers.openai_client import create_openai_client
from tools.find import create_find_tool
from tools.ls import create_ls_tool
from tools.read import create_read_tool


async def run_prompt(prompt, model_name, *, client_factory, base_url=None, cwd: str | Path | None = None):
    client = create_openai_client(client_factory, base_url=base_url)
    tools = {}
    tool_definitions = []
    if cwd is not None:
        tools["read"] = create_read_tool(cwd)
        tool_definitions.append({
            "name": "read",
            "description": "读取 UTF-8 文本文件。",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        })
        tools["ls"] = create_ls_tool(cwd)
        tool_definitions.append({
            "name": "ls",
            "description": "列出目录内容。",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        })
        tools["find"] = create_find_tool(cwd)
        tool_definitions.append({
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
        })

    try:
        model = OpenAIChatModel(client, model_name, tool_definitions=tool_definitions)
        user = {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
        return await run_agent([user], model, tools)
    finally:
        await client.close()
