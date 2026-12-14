from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from water_agent.agent_session import AgentSession
from water_agent.compaction import ContextBudget
from water_agent.providers.model_registry import (
    ModelRegistry,
    normalize_model_input,
    require_image_input,
)
from water_agent.providers.openai_chat import OpenAIChatModel
from water_agent.providers.openai_client import create_openai_client
from water_agent.session_store import SessionStore
from water_agent.skills import Skill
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
    store_factory: Callable[[], SessionStore] | None = None,
    initial_store: SessionStore | None = None,
    model_inputs: dict[str, list[str]] | None = None,
    context_budget: ContextBudget | None = None,
    skills: dict[str, Skill] | None = None,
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

        registry = ModelRegistry()
        candidates = {model_name: ["text"], **(model_inputs or {})}
        for name, inputs in candidates.items():
            adapter = OpenAIChatModel(client, name, tool_definitions=tool_definitions)
            registry.register("openai", name, adapter, input=inputs)

        def resolve_model(name: str, require_images: bool) -> OpenAIChatModel:
            try:
                return registry.get_model("openai", name, require_images=require_images)
            except KeyError:
                raise ValueError(f"未知模型 {name}，可选模型：{', '.join(candidates)}") from None

        session = AgentSession(
            resolve_model(model_name, False),
            tools,
            model_name=model_name,
            resolve_model=resolve_model,
            system_prompt=system_prompt,
            store_factory=store_factory,
            initial_store=initial_store,
            context_budget=context_budget,
            tool_definitions=tool_definitions,
            skills=skills,
        )

        if session.requires_images:
            require_image_input(model_name, normalize_model_input(candidates[model_name]))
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
    store_factory: Callable[[], SessionStore] | None = None,
    initial_store: SessionStore | None = None,
    images: list[dict[str, str]] | None = None,
    model_input: list[str] | tuple[str, ...] | None = None,
    on_event: Callable[[dict], None] | None = None,
    stream_text: bool = True,
    context_budget: ContextBudget | None = None,
    skills: dict[str, Skill] | None = None,
) -> list[dict]:

    model_inputs = None
    if model_input is not None:
        modalities = normalize_model_input(model_input)
        model_inputs = {model_name: list(modalities)}

        if images:
            require_image_input(model_name, modalities)

    async with create_session(
        model_name,
        client_factory=client_factory,
        base_url=base_url,
        cwd=cwd,
        enabled_tools=enabled_tools,
        system_prompt=system_prompt,
        store_factory=store_factory,
        initial_store=initial_store,
        model_inputs=model_inputs,
        context_budget=context_budget,
        skills=skills,
    ) as session:

        # JSON 的非流式模式仍需要工具和压缩事件，单独关闭文本增量。
        if on_event is not None and not stream_text:
            return await session.prompt(prompt, images=images, on_event=on_event, stream_text=False)
        return await session.prompt(prompt, images=images, on_event=on_event)
