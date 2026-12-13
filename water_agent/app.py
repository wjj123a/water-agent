from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from water_agent.agent_session import AgentSession
from water_agent.providers.model_registry import (
    normalize_model_input,
    require_image_input,
)
from water_agent.providers.openai_chat import OpenAIChatModel
from water_agent.providers.openai_client import create_openai_client
from water_agent.tools.registry import create_workspace_tools


@asynccontextmanager
async def create_session(
    model_name: str,
    *,
    client_factory,
    base_url: str | None = None,
    cwd: str | Path | None = None,
    enabled_tools: list[str] | None = None,
    system_prompt: str | None = None,
) -> AsyncIterator[AgentSession]:

    client = create_openai_client(
        client_factory,
        base_url=base_url,
    )

    try:
        tools = {}
        tool_definitions = []

        if cwd is not None:
            tools, tool_definitions = create_workspace_tools(
                cwd, enabled_tools
            )

        model = OpenAIChatModel(
            client,
            model_name,
            tool_definitions=tool_definitions,
        )

        session = AgentSession(
            model,
            tools,
            system_prompt=system_prompt,
            tool_definitions=tool_definitions,
        )

        yield session

    finally:
        await client.close()


async def run_prompt(
    prompt: str,
    model_name: str,
    *,
    client_factory,
    base_url: str | None = None,
    cwd: str | Path | None = None,
    enabled_tools: list[str] | None = None,
    system_prompt: str | None = None,
    images: list[dict[str, str]] | None = None,
    model_input: list[str] | tuple[str, ...] | None = None,
    on_event: Callable[[dict], None] | None = None,
) -> list[dict]:

    if model_input is not None:
        modalities = normalize_model_input(model_input)

        if images:
            require_image_input(model_name, modalities)

    async with create_session(
        model_name,
        client_factory=client_factory,
        base_url=base_url,
        cwd=cwd,
        enabled_tools=enabled_tools,
        system_prompt=system_prompt,
    ) as session:

        return await session.prompt(
            prompt,
            images=images,
            on_event=on_event,
        )
