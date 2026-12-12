from pathlib import Path

from agent.loop import run_agent
from providers.openai_chat import OpenAIChatModel
from providers.openai_client import create_openai_client
from tools.registry import create_workspace_tools


async def run_prompt(prompt, model_name, *, client_factory, base_url=None, cwd: str | Path | None = None,enabled_tools: list[str] | None = None):
    client = create_openai_client(client_factory, base_url=base_url)
    try:
        tools = {}
        tool_definitions = []
        if cwd is not None:
            tools, tool_definitions = create_workspace_tools(cwd,enabled_tools)

        model = OpenAIChatModel(client, model_name, tool_definitions=tool_definitions)
        user = {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
        return await run_agent([user], model, tools,tool_definitions=tool_definitions)
    finally:
        await client.close()
