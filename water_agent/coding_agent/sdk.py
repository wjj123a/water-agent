"""Python 进程内的异步会话入口。"""

import asyncio
import inspect
import warnings
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, TypeVar

from water_agent.agent.events import notify_observer
from water_agent.agent.result import AgentResult
from water_agent.ai.models import ModelSpec, require_image_input
from water_agent.ai.options import ModelOptions
from water_agent.coding_agent.compaction import ContextBudget
from water_agent.coding_agent.core.app import create_session
from water_agent.coding_agent.core.model_requests import RetryPolicy
from water_agent.coding_agent.core.startup import SessionFiles, load_startup
from water_agent.coding_agent.extensions import ExtensionSource
from water_agent.coding_agent.mcp.config import McpServer
from water_agent.coding_agent.mcp.context import McpContext
from water_agent.coding_agent.models import CredentialResolver
from water_agent.coding_agent.resources.prompt_templates import PromptTemplate
from water_agent.coding_agent.resources.skills import Skill
from water_agent.coding_agent.session.export import WARNING, export_session
from water_agent.coding_agent.session.session import AgentSession

T = TypeVar("T")
EventHandler = Callable[[dict], None]


class Agent:
    """由 create_agent 管理的单个会话。每次只执行一个提问或压缩操作。"""

    def __init__(self, session: AgentSession, model_input: tuple[str, ...]):
        self._session = session
        self._model_input = model_input
        self._listeners: dict[object, EventHandler] = {}
        self._active: asyncio.Task | None = None
        self._prompting = False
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

    def _check_idle(self) -> None:
        self._check_open()
        if self._active is not None:
            raise RuntimeError("当前会话正在运行，请等待任务完成或调用 abort()")

    def get_messages(self, *, offset: int = 0, limit: int | None = None) -> list[dict]:
        self._check_open()
        return self._session.get_messages(offset=offset, limit=limit)

    def get_tree(self) -> list[dict]:
        self._check_open()
        return self._session.get_tree()

    def get_entries(self, *, since: str | None = None, limit: int | None = None) -> list[dict]:
        self._check_open()
        return self._session.get_entries(since=since, limit=limit)

    def get_last_assistant_text(self) -> str | None:
        self._check_open()
        return self._session.get_last_assistant_text()

    def get_fork_messages(self) -> list[dict]:
        self._check_open()
        return self._session.get_fork_messages()

    def get_available_models(self) -> list[dict]:
        self._check_open()
        return self._session.get_available_models()

    def get_session_stats(self) -> dict:
        self._check_open()
        return self._session.get_session_stats()

    def set_session_name(self, name: str) -> None:
        self._check_idle()
        self._session.set_session_name(name)

    def clear_queue(self) -> dict[str, list[str]]:
        self._check_open()
        return self._session.clear_queue()

    def _queue(self, text: str, *, follow: bool) -> None:
        self._check_open()
        if not self._prompting:
            raise RuntimeError("仅在提问运行期间接受排队输入")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("消息必须为非空文本")
        if follow:
            self._session.follow_up(text)
        else:
            self._session.steer(text)

    def steer(self, text: str) -> None:
        self._queue(text, follow=False)

    def follow_up(self, text: str) -> None:
        self._queue(text, follow=True)

    async def new_session(self) -> None:
        self._check_idle()
        self._session.reset()

    async def switch_session(self, path: str | Path) -> None:
        await self._run(lambda: self._session.switch_session(path))

    async def branch(self, entry_id: str, *, summarize: bool = False,
                     custom_instructions: str | None = None) -> str | None:
        return await self._run(lambda: self._session.navigate_tree(
            entry_id, summarize=summarize, custom_instructions=custom_instructions,
        ))

    async def fork(self, entry_id: str) -> Path:
        self._check_idle()
        return self._session.fork(entry_id)

    async def clone(self) -> Path:
        self._check_idle()
        return self._session.clone()

    async def export_html(self, output_path: str | Path) -> Path:
        self._check_idle()
        warnings.warn(WARNING, stacklevel=2)
        return export_session(self._session, output_path, "html")

    async def export_jsonl(self, output_path: str | Path) -> Path:
        self._check_idle()
        warnings.warn(WARNING, stacklevel=2)
        return export_session(self._session, output_path, "jsonl")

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
        self._check_idle()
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
        self._check_idle()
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

        self._check_idle()
        self._prompting = True
        try:
            return await self._run(submit)
        finally:
            self._prompting = False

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
    if not persist and (resume is not None or continue_recent):
        raise ValueError("恢复历史需要启用会话保存")

    workspace = Path(cwd or Path.cwd()).expanduser().resolve()
    user_dir = Path.home() / ".water_agent"
    files = SessionFiles(workspace, user_dir, session_dir)
    initial = files.restore(resume, continue_recent)
    startup = load_startup(workspace, user_dir, model=model_name, agnes=agnes, base_url=base_url,
                           models=models, model_inputs=model_inputs, sdk=True)
    model_name = startup.select(initial, bool(extensions))
    settings, models, model_inputs = startup.settings, startup.models, startup.inputs
    base_url = settings.get("base_url")
    options = ModelOptions().merge(settings.get("model_options")).merge(model_options)
    if retry is None:
        retry = settings.get("retry")
    elif isinstance(retry, dict):
        retry = {**(settings.get("retry") or {}), **retry}

    if client_factory is None:
        from openai import AsyncOpenAI

        client_factory = AsyncOpenAI

    async with create_session(
        model_name, client_factory=client_factory, base_url=base_url, cwd=workspace,
        credentials=credentials,
        retry=retry, model_options=options,
        enabled_tools=enabled_tools or [], system_prompt=system_prompt,
        tool_execution=tool_execution,
        store_factory=files if persist else None, initial_store=initial,
        context_budget=context_budget, model_inputs=model_inputs, models=models,
        skills=skills, prompt_templates=prompt_templates,
        extensions=extensions, mcp_servers=mcp_servers,
    ) as session:
        agent = Agent(session, tuple((model_inputs or {}).get(model_name, ["text"])))
        try:
            yield agent
        finally:
            await agent._close()
