from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from copy import deepcopy
from pathlib import Path

from water_agent.agent_session import AgentSession
from water_agent.compaction import ContextBudget
from water_agent.extensions import ExtensionAPI, ExtensionSource, load_extensions
from water_agent.mcp import McpServer, connect_mcp
from water_agent.prompt_templates import PromptTemplate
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
    prompt_templates: dict[str, PromptTemplate] | None = None,
    extensions: list[ExtensionSource] | None = None,
    mcp_servers: dict[str, McpServer] | None = None,
) -> AsyncIterator[AgentSession]:

    async with AsyncExitStack() as stack:
        api = None
        mcp = None
        if extensions or mcp_servers:
            api = ExtensionAPI(Path(cwd or Path.cwd()).resolve())
            stack.callback(api.close)
            load_extensions(api, extensions or [])
            if mcp_servers:
                mcp = await stack.enter_async_context(connect_mcp(api, mcp_servers, enabled_tools))
        tools = {}
        tool_definitions: list[dict] = []

        if cwd is not None:
            tools, tool_definitions = create_workspace_tools(
                cwd, enabled_tools
            )
        if api is not None:
            for name, (definition, execute) in api.tools.items():
                if enabled_tools is None or name in enabled_tools:
                    tools[name] = execute
                    tool_definitions.append(definition)

        registry = ModelRegistry()
        candidates = {model_name: ["text"], **(model_inputs or {})}
        client = None

        def resolve_model(name: str, require_images: bool) -> Callable:
            nonlocal client
            provider, separator, local_name = name.partition("::")
            if not separator:
                provider, local_name = "openai", name
            if name not in candidates and not (api and provider in api.providers):
                raise ValueError(f"未知模型 {name}，可选模型：{', '.join(candidates)}")
            if not registry.contains(provider, local_name):
                adapter: Callable
                if provider == "openai":
                    if client is None:
                        client = create_openai_client(client_factory, base_url=base_url)
                        stack.push_async_callback(client.close)
                    adapter = OpenAIChatModel(client, local_name, tool_definitions=tool_definitions)
                else:
                    if api is None or provider not in api.providers or not local_name:
                        raise ValueError(f"未注册的模型提供方或无效的模型名 {name}")
                    adapter = api.providers[provider](local_name, deepcopy(tool_definitions))
                    if not callable(adapter):
                        raise ValueError(f"提供方 {provider} 未返回可调用的模型适配器")
                    close_adapter = getattr(adapter, "aclose", None)
                    if callable(close_adapter):
                        stack.push_async_callback(close_adapter)
                registry.register(provider, local_name, adapter, input=candidates.get(name, ["text"]))
            return registry.get_model(provider, local_name, require_images=require_images)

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
            prompt_templates=prompt_templates,
            extensions=api,
            mcp=mcp,
        )

        if session.requires_images:
            require_image_input(model_name, normalize_model_input(candidates[model_name]))
        if api is not None:
            stack.callback(api.end_session, "close")
            api.start_session("resume" if initial_store is not None else "start")
        yield session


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
    prompt_templates: dict[str, PromptTemplate] | None = None,
    extensions: list[ExtensionSource] | None = None,
    mcp_servers: dict[str, McpServer] | None = None,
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
        prompt_templates=prompt_templates,
        extensions=extensions,
        mcp_servers=mcp_servers,
    ) as session:

        # JSON 的非流式模式仍需要工具和压缩事件，单独关闭文本增量。
        if on_event is not None and not stream_text:
            return await session.prompt(prompt, images=images, on_event=on_event, stream_text=False)
        return await session.prompt(prompt, images=images, on_event=on_event)
