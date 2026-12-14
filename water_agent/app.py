from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Literal

from water_agent.agent.messages import has_images
from water_agent.agent_session import AgentSession
from water_agent.compaction import ContextBudget
from water_agent.extensions import ExtensionAPI, ExtensionSource, load_extensions
from water_agent.mcp import McpServer, connect_mcp
from water_agent.prompt_templates import PromptTemplate
from water_agent.providers.model_registry import (
    CHAT_API, ModelRegistry, ModelSpec, RegisteredModel, normalize_model_input, parse_models, require_image_input,
)
from water_agent.providers.auth import CredentialResolver
from water_agent.model_requests import RetryPolicy
from water_agent.providers.options import ModelOptions
from water_agent.providers.clients import ProviderClients, known_provider
from water_agent.providers.openai_client import AGNES_CN_BASE_URL
from water_agent.providers.custom import custom_id
from water_agent.providers.protocols.transport import PROVIDERS
from water_agent.session_store import SessionStore, build_session_context
from water_agent.skills import Skill
from water_agent.tools.registry import create_workspace_tools


@asynccontextmanager
async def create_session(
    model_name: str,
    *,
    client_factory,
    credentials: CredentialResolver | None = None,
    allow_login: bool = False,
    retry: RetryPolicy | dict | None = None,
    model_options: ModelOptions | dict | None = None,
    base_url: str | None = None,
    cwd: str | Path | None = None,
    enabled_tools: list[str] | None = None,
    tool_execution: Literal["sequential", "parallel"] = "sequential",
    system_prompt: str | None = None,
    store_factory: Callable[[], SessionStore] | None = None,
    initial_store: SessionStore | None = None,
    model_inputs: dict[str, list[str]] | None = None,
    models: dict[str, ModelSpec] | None = None,
    needs_images: bool = False,
    context_budget: ContextBudget | None = None,
    auto_compact: bool = True,
    skills: dict[str, Skill] | None = None,
    prompt_templates: dict[str, PromptTemplate] | None = None,
    extensions: list[ExtensionSource] | None = None,
    mcp_servers: dict[str, McpServer] | None = None,
) -> AsyncIterator[AgentSession]:

    catalog = parse_models(models)
    default_provider = "agnes" if base_url in (AGNES_CN_BASE_URL, AGNES_CN_BASE_URL + "/") else "openai"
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
        candidates = dict.fromkeys([model_name, *(model_inputs or {})])
        credentials = credentials or CredentialResolver()
        clients = ProviderClients(stack, credentials, client_factory, tool_definitions, base_url)

        def describe(name: str) -> ModelSpec:
            if catalog is not None:
                spec = catalog.get(name)
                if spec is None:
                    raise ValueError(f"未知模型 {name}，可选模型：{', '.join(catalog)}")
            else:
                provider, separator, local_name = name.partition("::")
                if not separator:
                    provider, local_name = default_provider, name
                if custom_id(provider):
                    return credentials.custom.describe(provider, local_name)
                if name not in candidates and not (api and provider in api.providers) and not (
                    separator and known_provider(provider)
                ):
                    raise ValueError(f"未知模型 {name}，可选模型：{', '.join(candidates)}")
                if provider in ("openai", "agnes"):
                    protocol = CHAT_API
                elif api and provider in api.providers:
                    protocol = "custom"
                else:
                    protocol = next((key for key, providers in PROVIDERS.items() if provider in providers), "custom")
                spec = ModelSpec(provider, local_name, protocol)
            if model_inputs and name in model_inputs:
                spec = replace(spec, input_types=normalize_model_input(model_inputs[name]))
            return spec

        def resolve_model(name: str, require_images: bool, *, startup: bool = False) -> RegisteredModel:
            spec = describe(name)
            if require_images:
                require_image_input(name, spec.input_types)
            provider, local_name = spec.provider, spec.model_id
            if spec.api != "custom" or provider in ("openai", "agnes"):
                return clients.select(spec, allow_login=startup and allow_login)
            if not registry.contains(provider, local_name, api=spec.api):
                if api is None or provider not in api.providers:
                    raise ValueError(f"未注册的模型提供方 {provider}，模型 {name}")
                adapter = api.providers[provider](local_name, deepcopy(tool_definitions))
                close_adapter = getattr(adapter, "aclose", None)
                if callable(close_adapter):
                    stack.push_async_callback(close_adapter)
                registry.register_spec(spec, adapter)
            adapter = registry.get_model(provider, local_name, api=spec.api)
            return RegisteredModel(spec, adapter)

        if initial_store is not None and not needs_images:
            context = build_session_context(initial_store.get_branch())
            needs_images = has_images(row["message"] for row in context.replay_entries())
        def available_models() -> dict[str, ModelSpec]:
            if catalog is not None:
                return {name: describe(name) for name in catalog}
            # 恢复时的自定义连接可能已被移除。动态目录由 GUI 从当前用户配置刷新。
            return {name: describe(name) for name in candidates if not custom_id(name.partition("::")[0])}

        session = AgentSession(
            resolve_model(model_name, needs_images, startup=True),
            tools,
            cwd=cwd,
            available_models=available_models,
            describe_model=describe,
            credentials=credentials,
            retry=retry,
            model_options=model_options,
            model_name=model_name,
            resolve_model=resolve_model,
            system_prompt=system_prompt,
            store_factory=store_factory,
            initial_store=initial_store,
            context_budget=context_budget,
            auto_compact=auto_compact,
            tool_definitions=tool_definitions,
            tool_execution=tool_execution,
            skills=skills,
            prompt_templates=prompt_templates,
            extensions=api,
            mcp=mcp,
        )

        if api is not None:
            stack.callback(api.end_session, "close")
            api.start_session("resume" if initial_store is not None else "start")
        yield session


async def run_prompt(
    prompt: str,
    model_name: str,
    *,
    client_factory,
    credentials: CredentialResolver | None = None,
    retry: RetryPolicy | dict | None = None,
    model_options: ModelOptions | dict | None = None,
    base_url: str | None = None,
    cwd: str | Path | None = None,
    enabled_tools: list[str] | None = None,
    tool_execution: Literal["sequential", "parallel"] = "sequential",
    system_prompt: str | None = None,
    store_factory: Callable[[], SessionStore] | None = None,
    initial_store: SessionStore | None = None,
    images: list[dict[str, str]] | None = None,
    model_input: list[str] | tuple[str, ...] | None = None,
    models: dict[str, ModelSpec] | None = None,
    on_event: Callable[[dict], None] | None = None,
    stream_text: bool = True,
    context_budget: ContextBudget | None = None,
    auto_compact: bool = True,
    skills: dict[str, Skill] | None = None,
    prompt_templates: dict[str, PromptTemplate] | None = None,
    extensions: list[ExtensionSource] | None = None,
    mcp_servers: dict[str, McpServer] | None = None,
) -> list[dict]:

    model_inputs = None
    if images and model_input is None and models is None:
        # 旧版低层入口允许调用者自行确认图片能力。CLI 和 SDK 仍默认只接受文本。
        model_input = ("text", "image")
    if model_input is not None:
        modalities = normalize_model_input(model_input)
        model_inputs = {model_name: list(modalities)}

    async with create_session(
        model_name,
        client_factory=client_factory,
        credentials=credentials,
        retry=retry,
        model_options=model_options,
        base_url=base_url,
        cwd=cwd,
        enabled_tools=enabled_tools,
        tool_execution=tool_execution,
        system_prompt=system_prompt,
        store_factory=store_factory,
        initial_store=initial_store,
        model_inputs=model_inputs,
        models=models,
        needs_images=bool(images),
        context_budget=context_budget,
        auto_compact=auto_compact,
        skills=skills,
        prompt_templates=prompt_templates,
        extensions=extensions,
        mcp_servers=mcp_servers,
    ) as session:

        # JSON 的非流式模式仍需要工具和压缩事件，单独关闭文本增量。
        if on_event is not None and not stream_text:
            return await session.prompt(prompt, images=images, on_event=on_event, stream_text=False)
        return await session.prompt(prompt, images=images, on_event=on_event)
