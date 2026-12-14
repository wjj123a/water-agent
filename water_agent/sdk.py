"""Python 进程内的异步会话入口。"""

import asyncio
import inspect
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, TypeVar
from uuid import uuid4

from water_agent.agent.events import notify_observer
from water_agent.agent.result import AgentResult
from water_agent.agent_session import AgentSession
from water_agent.app import create_session
from water_agent.compaction import ContextBudget
from water_agent.config import load_settings
from water_agent.model_requests import RetryPolicy
from water_agent.providers.options import ModelOptions
from water_agent.extensions import ExtensionSource
from water_agent.mcp import McpServer
from water_agent.mcp_context import McpContext
from water_agent.prompt_templates import PromptTemplate
from water_agent.providers.auth import CredentialResolver
from water_agent.providers.model_registry import ModelSpec, require_image_input
from water_agent.providers.openai_client import AGNES_CN_BASE_URL, AGNES_TEST_MODEL
from water_agent.session_store import SessionStore, session_directory
from water_agent.skills import Skill

T = TypeVar("T")
EventHandler = Callable[[dict], None]


class Agent:
    """由 create_agent 管理的单个会话。每次只执行一个提问或压缩操作。"""

    def __init__(self, session: AgentSession, model_input: tuple[str, ...]):
        self._session = session
        self._model_input = model_input
        self._listeners: dict[object, EventHandler] = {}
        self._active: asyncio.Task | None = None
        self._closed = False

    @property
    def model_spec(self) -> ModelSpec | None:
        return self._session.model_spec

    @property
    def session_file(self) -> Path | None:
        return self._session.session_file

    @property
    def mcp(self) -> McpContext:
        """直接预览服务数据，不请求模型或修改历史。"""
        self._check_open()
        if self._session.mcp is None:
            raise ValueError("未配置 MCP 服务")
        return self._session.mcp

    @property
    def messages(self) -> list[dict]:
        """返回当前模型可见历史的独立副本。"""
        return deepcopy(self._session.messages)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("会话已关闭")

    def subscribe(self, handler: EventHandler) -> Callable[[], None]:
        """订阅多个回合的事件，返回可重复调用的退订函数。"""
        self._check_open()
        if not callable(handler) or inspect.iscoroutinefunction(handler):
            raise TypeError("事件处理器必须为同步函数")
        key = object()
        self._listeners[key] = handler

        def unsubscribe() -> None:
            self._listeners.pop(key, None)

        return unsubscribe

    def _emit(self, event: dict) -> None:
        for handler in tuple(self._listeners.values()):
            notify_observer(handler, deepcopy(event))

    async def _run(self, operation: Callable[[], Coroutine[Any, Any, T]]) -> T:
        self._check_open()
        if self._active is not None:
            raise RuntimeError("当前会话正在运行，请等待任务完成或调用 abort()")
        self._active = asyncio.create_task(operation())
        try:
            return await self._active
        finally:
            self._active = None

    @property
    def usage(self) -> dict:
        return asdict(self._session.usage_stats)

    @property
    def model_options(self) -> ModelOptions:
        return self._session.model_options

    def set_thinking(self, level: str, budget: int | None = None) -> None:
        self._check_open()
        if self._active is not None:
            raise RuntimeError("当前会话正在运行")
        self._session.set_thinking(level, budget)

    async def prompt(
        self, text: str, *, stream: bool = True, images: list[dict[str, str]] | None = None,
        options: ModelOptions | dict | None = None,
    ) -> AgentResult:
        """提交一次输入。模型拒绝或截断通过结果报告，预算和存储异常向上传递。"""
        async def submit() -> AgentResult:
            if images and self.model_spec is None:
                require_image_input(self._session.model_name or "", self._model_input)
            history = await self._session.prompt(
                text, images=deepcopy(images), on_event=self._emit if self._listeners else None,
                stream_text=stream, options=options,
            )
            return AgentResult.from_history(history)

        return await self._run(submit)

    async def set_model(self, name: str) -> None:
        """切换当前会话的模型，失败时保留原选择。"""
        await self._run(lambda: self._session.switch_model(name))

    async def compact(
        self, *, keep_recent_tokens: int = 20_000, custom_instructions: str | None = None,
    ) -> str | None:
        """压缩已保存的历史，返回新节点 ID 或 None。"""
        return await self._run(lambda: self._session.compact(
            keep_recent_tokens=keep_recent_tokens, custom_instructions=custom_instructions,
        ))

    async def abort(self) -> None:
        """取消当前操作并等待清理完成。等待该操作的调用方会收到 CancelledError。"""
        task = self._active
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _close(self) -> None:
        self._closed = True
        try:
            await self.abort()
        finally:
            self._listeners.clear()


@asynccontextmanager
async def create_agent(
    model_name: str | None = None,
    *,
    agnes: bool = False,
    credentials: CredentialResolver | None = None,
    retry: RetryPolicy | dict | None = None,
    model_options: ModelOptions | dict | None = None,
    base_url: str | None = None,
    cwd: str | Path | None = None,
    enabled_tools: list[str] | None = None,
    tool_execution: Literal["sequential", "parallel"] = "sequential",
    system_prompt: str | None = None,
    persist: bool = True,
    session_dir: str | Path | None = None,
    resume: str | Path | None = None,
    continue_recent: bool = False,
    context_budget: ContextBudget | None = None,
    model_inputs: dict[str, list[str]] | None = None,
    models: dict[str, ModelSpec] | None = None,
    skills: dict[str, Skill] | None = None,
    prompt_templates: dict[str, PromptTemplate] | None = None,
    extensions: list[ExtensionSource] | None = None,
    mcp_servers: dict[str, McpServer] | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> AsyncIterator[Agent]:
    """创建可复用的异步 Agent。默认保存会话，工作区工具需要显式列出。"""
    if resume is not None and continue_recent:
        raise ValueError("resume 和 continue_recent 不能同时使用")
    if not persist and (resume is not None or continue_recent):
        raise ValueError("恢复历史需要启用会话保存")
    if agnes and base_url is not None:
        raise ValueError("agnes 和 base_url 不能同时指定")

    workspace = Path(cwd or Path.cwd()).expanduser().resolve()
    user_dir = Path.home() / ".water_agent"
    directory = session_directory(workspace, user_dir, session_dir)
    initial = None
    if resume is not None:
        initial = SessionStore.open_for_workspace(workspace / Path(resume).expanduser(), cwd=workspace)
    elif continue_recent:
        initial = SessionStore.open_recent(directory, cwd=workspace)

    # 会话仅记录模型名。即使恢复了模型名，也要沿用调用方选定的服务地址。
    settings = {}
    configured = load_settings(workspace, {}, user_dir=user_dir)
    if model_name is None or (models is None and configured.get("models") is not None):
        settings = configured
    options = ModelOptions().merge(configured.get("model_options")).merge(model_options)
    if retry is None:
        retry = configured.get("retry")
    elif isinstance(retry, dict):
        retry = {**(configured.get("retry") or {}), **retry}
    if agnes:
        base_url = AGNES_CN_BASE_URL
    elif base_url is None:
        base_url = settings.get("base_url")
    if model_name is None:
        saved_model = initial.model_name if initial is not None else None
        model_name = saved_model or (AGNES_TEST_MODEL if agnes else settings.get("model_name"))
    if model_inputs is None:
        model_inputs = settings.get("model_inputs")
    if models is None:
        models = settings.get("models")
    if not model_name or not model_name.strip():
        raise ValueError("请指定 model_name、使用 agnes=True 或配置用户默认模型")

    if client_factory is None:
        from openai import AsyncOpenAI

        client_factory = AsyncOpenAI

    def new_store() -> SessionStore:
        return SessionStore.create(directory / f"{uuid4().hex}.jsonl", cwd=workspace)

    async with create_session(
        model_name, client_factory=client_factory, base_url=base_url, cwd=workspace,
        credentials=credentials,
        retry=retry, model_options=options,
        enabled_tools=enabled_tools or [], system_prompt=system_prompt,
        tool_execution=tool_execution,
        store_factory=new_store if persist else None, initial_store=initial,
        context_budget=context_budget, model_inputs=model_inputs, models=models,
        skills=skills, prompt_templates=prompt_templates,
        extensions=extensions, mcp_servers=mcp_servers,
    ) as session:
        agent = Agent(session, tuple((model_inputs or {}).get(model_name, ["text"])))
        try:
            yield agent
        finally:
            await agent._close()
