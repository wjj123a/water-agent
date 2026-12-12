from pathlib import Path

from water_agent.agent.loop import run_agent
from water_agent.providers.model_registry import normalize_model_input, require_image_input
from water_agent.providers.openai_chat import OpenAIChatModel
from water_agent.providers.openai_client import create_openai_client
from water_agent.tools.registry import create_workspace_tools


async def run_prompt(
    prompt,
    model_name,
    *,
    client_factory,
    base_url=None,
    cwd: str | Path | None = None,
    enabled_tools: list[str] | None = None,
    system_prompt: str | None = None,
    images: list[dict[str, str]] | None = None,
    model_input: list[str] | tuple[str, ...] | None = None,
):
    if model_input is not None:
        modalities = normalize_model_input(model_input)
        if images:
            require_image_input(model_name, modalities)

    client = create_openai_client(client_factory, base_url=base_url)
    try:
        tools = {}
        tool_definitions = []
        if cwd is not None:
            tools, tool_definitions = create_workspace_tools(cwd, enabled_tools)

        model = OpenAIChatModel(client, model_name, tool_definitions=tool_definitions)
        messages = []
        if system_prompt:
            messages.append({
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}],
            })
        message = {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
        if images is not None:
            message["content"].extend(images)
        messages.append(message)

        return await run_agent(messages, model, tools, tool_definitions=tool_definitions)
    finally:
        await client.close()
