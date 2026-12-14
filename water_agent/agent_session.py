import inspect
from collections import deque
from copy import deepcopy
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal
from uuid import uuid4

from water_agent.agent.events import event_scope
from water_agent.agent.loop import run_agent
from water_agent.agent.messages import has_images, is_failed_reply, iter_replay
from water_agent.agent.result import AgentResult
from water_agent.compaction import (
    ContextBudget, ContextBudgetExceeded, estimate_context_tokens, generate_summary, prepare_compaction,
    resolve_context_budget, generate_branch_summary, estimate_tokens, find_cut_point,
)
from water_agent.context_files import collect_files
from water_agent.prompt_templates import PromptTemplate
from water_agent.extensions import ExtensionAPI
from water_agent.mcp_context import McpContext, is_mcp_command
from water_agent.providers.auth import CredentialResolver
from water_agent.model_requests import RetryPolicy, request_model
from water_agent.providers.options import ModelOptions, wire_options
from water_agent.usage import UsageStats
from water_agent.providers.model_registry import ModelSpec, RegisteredModel, require_image_input
from water_agent.resources import FileContext, expand_user_input
from water_agent.session_store import (
    SessionContext, SessionStore, build_session_context, branch_summary_message, page_bounds, validate_session_name,
    validate_tags,
)
from water_agent.startup import SessionFiles
from water_agent.skills import Skill, format_skills_for_prompt


class AgentSession:
    def __init__(
        self,
        model,
        tools,
        *,
        model_name: str | None = None,
        cwd: str | Path | None = None,
        available_models: Callable[[], dict[str, ModelSpec]] | None = None,
        describe_model: Callable[[str], ModelSpec] | None = None,
        credentials: CredentialResolver | None = None,
        retry: RetryPolicy | dict | None = None,
        model_options: ModelOptions | dict | None = None,
        resolve_model: Callable[[str, bool], Callable[..., Awaitable[dict]]] | None = None,
        system_prompt: str | None = None,
        tool_definitions: list[dict] | None = None,
        tool_execution: Literal["sequential", "parallel"] = "sequential",
        store_factory: Callable[[], SessionStore] | None = None,
        initial_store: SessionStore | None = None,
        context_budget: ContextBudget | None = None,
        auto_compact: bool = True,
        skills: dict[str, Skill] | None = None,
        prompt_templates: dict[str, PromptTemplate] | None = None,
        extensions: ExtensionAPI | None = None,
        mcp: McpContext | None = None,
    ):
        self.model = model
        self.model_name = model_name
        self.cwd = Path(cwd or (initial_store.header["cwd"] if initial_store else Path.cwd())).resolve()
        self._available_models = available_models
        self._describe_model = describe_model
        self._memory_id: str | None = None
        self.session_name: str | None = None
        self.session_tags: list[str] = []
        self.credentials = credentials
        self.retry = RetryPolicy.parse(retry)
        self.model_options = ModelOptions().merge(model_options)
        if self.model_spec:
            wire_options(self.model_spec, self.model_options)
        self._resolve_model = resolve_model
        self.tools = tools
        self.tool_definitions = tool_definitions
        self.tool_execution = tool_execution
        self._budget_override = context_budget
        self._auto_compact = auto_compact
        self.compaction_options: dict = {}
        self.context_budget = self._budget_for(model)
        self.mcp = mcp
        self.skills = dict(skills or {})
        self.prompt_templates = dict(prompt_templates or {})
        catalog = format_skills_for_prompt(self.skills) if "read" in tools else ""
        self._system_prompt = "\n\n".join(part for part in (system_prompt, catalog) if part)
        self._store_factory = store_factory
        self._store: SessionStore | None = None
        self._running = False
        self._steering: deque[dict] = deque()
        self._follow_ups: deque[dict] = deque()
        self.extensions: ExtensionAPI | None = None
        self.reset()
        self.extensions = extensions
        if extensions is not None:
            for name in extensions.commands:
                self.prompt_templates.pop(name, None)
        if initial_store is not None:
            self._store = initial_store
            self.session_name = initial_store.name
            self.session_tags = initial_store.tags.copy()
            self.usage_stats = initial_store.restore_usage()
            self.messages.extend(build_session_context(initial_store.get_branch()).to_messages())
            self._saved_count = len(self.messages)
            # 恢复提示在保存位置之后，继续写入时先补齐，打开后直接退出不会改动文件。
            self.messages.extend(initial_store.recovery_results())

    def _user_message(self, text: str, images: list[dict[str, str]] | None = None) -> dict:
        parts = text.split(maxsplit=1)
        if parts and parts[0] in ("/login", "/logout"):
            raise ValueError("登录和退出仅可在交互终端执行，请勿在消息中输入密钥")
        if is_mcp_command(text):
            raise ValueError("MCP 命令需要在会话空闲时执行")
        if self.extensions and self.extensions.command_for(text):
            raise ValueError("扩展命令需要在会话空闲时执行")
        text = expand_user_input(text, self.skills, self.prompt_templates)
        content = [{"type": "text", "text": text}]
        if images:
            content.extend(images)
        return {"role": "user", "content": content}

    def steer(self, text: str) -> None:
        """排入一条引导消息，在下一次请求模型前优先取用。"""
        self._steering.append(self._user_message(text))

    def follow_up(self, text: str) -> None:
        """排入一条后续任务，等工具调用和引导消息处理完再取用。"""
        self._follow_ups.append(self._user_message(text))

    def _take_steering(self) -> dict | None:
        return self._steering.popleft() if self._steering else None

    def _take_follow_up(self) -> dict | None:
        return self._follow_ups.popleft() if self._follow_ups else None

    def _clear_queues(self) -> None:
        self._steering.clear()
        self._follow_ups.clear()

    def clear_queue(self) -> dict[str, list[str]]:
        def texts(queue: deque[dict]) -> list[str]:
            return ["".join(b["text"] for b in m["content"] if b["type"] == "text") for m in queue]
        pending = {"steering": texts(self._steering), "followUp": texts(self._follow_ups)}
        self._clear_queues()
        return pending

    def get_available_models(self) -> list[dict]:
        if self._available_models is None:
            return [{"name": self.model_name}] if self.model_name else []
        catalog = self._available_models()
        if self.model_spec and self.model_name:
            catalog.setdefault(self.model_name, self.model_spec)
        return [{"name": name, **asdict(spec)} for name, spec in catalog.items()]

    def describe_model(self, name: str) -> ModelSpec:
        """查询模型能力，不连接服务或读取凭据。"""
        if self._describe_model is None:
            raise ValueError("当前会话没有配置模型目录")
        return self._describe_model(name)

    @property
    def requires_images(self) -> bool:
        return has_images(self.messages)

    @property
    def model_spec(self) -> ModelSpec | None:
        return self.model.spec if isinstance(self.model, RegisteredModel) else None

    def _budget_for(self, model: Callable, options: ModelOptions | None = None) -> ContextBudget | None:
        """每次从原始设置计算，切回大窗口时不会沿用小窗口的限制。"""
        spec = model.spec if isinstance(model, RegisteredModel) else None
        configured = self._budget_override
        policy = self._policy(spec)
        enabled = self._auto_compact and self.compaction_options.get("enabled", True)
        if policy and configured is None and spec and spec.context_window:
            configured = ContextBudget(spec.context_window)
        if configured is not None and policy:
            configured = replace(configured, auto_compact=configured.auto_compact and enabled,
                                 keep_recent_tokens=configured.keep_recent_tokens or policy.get("keepRecentTokens"),
                                 reserve_tokens=configured.reserve_tokens or policy.get("reserveTokens", 0))
        return resolve_context_budget(spec, options or self.model_options, configured, auto_compact=enabled)

    def _policy(self, spec: ModelSpec | None) -> dict:
        key = f"{spec.provider}/{spec.model_id}" if spec else self.model_name
        return {**self.compaction_options, **self.compaction_options.get("modelOverrides", {}).get(key, {})}

    @property
    def keep_recent_tokens(self) -> int:
        if self._budget_override and self._budget_override.keep_recent_tokens:
            return self._budget_override.keep_recent_tokens
        return self._policy(self.model_spec).get("keepRecentTokens", 20_000)

    def configure_compaction(self, options: dict) -> None:
        previous = self.compaction_options
        self.compaction_options = deepcopy(options)
        try:
            self.context_budget = self._budget_for(self.model)
        except ValueError:
            self.compaction_options = previous
            raise

    def set_thinking(self, level: str | None, budget: int | None = None) -> None:
        if self._running:
            raise RuntimeError("请等待当前任务结束后再切换推理等级")
        if self.model_spec is None:
            raise ValueError("当前模型没有声明推理能力")
        options = replace(self.model_options, thinking=level, thinking_budget=budget)
        wire_options(self.model_spec, options)
        self.model_options = options

    async def switch_model(self, name: str) -> None:
        """交互和 SDK 切换前先完成可能需要网络的授权，失败时不提交模型选择。"""
        if not self._running and self._resolve_model and self.credentials and name.strip() != self.model_name:
            target = self._resolve_model(name.strip(), self.requires_images)
            if isinstance(target, RegisteredModel) and target.spec.api != "custom":
                self._budget_for(target)
                await self.credentials.resolve(target.spec.provider)
        self.set_model(name)

    def _options_for(self, selected: Callable) -> ModelOptions:
        options = self.model_options
        if isinstance(selected, RegisteredModel):
            try:
                wire_options(selected.spec, options)
            except ValueError:
                options = replace(options, thinking=None, thinking_budget=None)
                wire_options(selected.spec, options)
        return options

    def set_model(self, name: str) -> None:
        if self._running:
            raise RuntimeError("请等待当前回复结束后再切换模型")
        if self._resolve_model is None:
            raise RuntimeError("当前会话没有配置模型选择器")

        name = name.strip()
        if not name:
            raise ValueError("模型名不能为空")
        if name == self.model_name:
            return

        selected = self._resolve_model(name, self.requires_images)
        budget = self._budget_for(selected)
        options = self._options_for(selected)
        # 先补写旧模型的消息，再保存新选择。写入失败时仍使用原适配器。
        self._save_pending_messages()
        if self._store is not None:
            self._store.append_model_change(name)
        self.model = selected
        self.model_options = options
        self.model_name = name
        self.context_budget = budget

    def _initial_messages(self) -> list[dict]:
        if not self._system_prompt:
            return []
        return [{
            "role": "system",
            "content": [{"type": "text", "text": self._system_prompt}],
        }]

    @property
    def session_file(self) -> Path | None:
        """首次持久化前或纯内存模式下返回 None。"""
        return self._store.path if self._store is not None else None

    @property
    def leaf_id(self) -> str | None:
        """当前已保存的消息或压缩节点。"""
        return self._store.leaf_id if self._store is not None else None

    def get_tree(self) -> list[dict]:
        """返回已保存的树副本，不触发新建会话文件。"""
        return self._store.get_tree() if self._store is not None else []

    @property
    def session_id(self) -> str:
        if self._store is not None:
            return self._store.header["id"]
        assert self._memory_id is not None
        return self._memory_id

    def get_messages(self, *, offset: int = 0, limit: int | None = None) -> list[dict]:
        return deepcopy(self.messages[page_bounds(offset, limit)])

    def get_entries(self, *, since: str | None = None, limit: int | None = None) -> list[dict]:
        if self._store is not None:
            return self._store.get_entries(since=since, limit=limit)
        page_bounds(0, limit)
        if since is not None:
            raise ValueError("since 不是已有的会话节点")
        return []

    def get_last_assistant_text(self) -> str | None:
        for message in reversed(self.messages):
            if message["role"] == "assistant":
                value = "".join(b["text"] for b in message["content"] if b["type"] == "text")
                if value.strip() or message.get("stop_reason") == "stop":
                    return value or None
        return None

    def get_fork_messages(self) -> list[dict]:
        return [{"entry_id": row["id"], "text": "".join(
            block["text"] for block in row["message"]["content"] if block["type"] == "text"
        )} for row in self.get_entries() if row["type"] == "message" and row["message"]["role"] == "user"
            and not row["message"].get("is_tool_attachment")]

    def set_session_tags(self, tags: list[str]) -> None:
        if self._running:
            raise RuntimeError("请等待当前任务结束后再修改标签")
        tags = validate_tags(tags)
        if self._store is not None:
            self._store.set_tags(tags)
        self.session_tags = tags

    def set_session_name(self, name: str) -> None:
        if self._running:
            raise RuntimeError("请等待当前任务结束后再命名")
        name = validate_session_name(name)
        if self._store is not None:
            self._store.set_name(name)
        self.session_name = name

    def get_session_stats(self) -> dict:
        messages = self._store.get_messages() if self._store else self.messages
        counts = {role: sum(m["role"] == role and not m.get("is_tool_attachment") for m in messages)
                  for role in ("user", "assistant", "tool_result")}
        calls = sum(b["type"] == "tool_call" for m in messages for b in m["content"])
        return {"session_id": self.session_id, "name": self.session_name, "model": self.model_name,
                "session_file": str(self.session_file) if self.session_file else None,
                "leaf_id": self.leaf_id, "user_messages": counts["user"], "assistant_messages": counts["assistant"],
                "tool_calls": calls, "tool_results": counts["tool_result"], "total_messages": sum(counts.values()),
                "usage": asdict(self.usage_stats)}

    def jsonl_snapshot(self) -> bytes:
        if self._running:
            raise RuntimeError("请等待当前任务结束后再导出")
        if self._store is not None:
            if not self._store.leaf_id:
                raise ValueError("空会话没有可恢复的记录")
            return self._store.snapshot_jsonl()
        return SessionStore.memory_jsonl(self.cwd, self.session_id, self.session_name, self.model_name,
                                         self.messages, self.usage_stats, self.session_tags)

    def _prepare_navigation(self, entry_id: str) -> SessionStore:
        if self._running:
            raise RuntimeError("请等待当前回复结束后再切换分支或复制会话")
        if self._store is None:
            raise RuntimeError("当前会话没有已保存的节点")
        if not isinstance(entry_id, str) or not entry_id:
            raise ValueError("目标必须是已有的消息节点")

        # 上一轮可能只保存了部分消息，补写后才能判断当前位置。
        self._save_pending_messages()
        return self._store

    def _messages_for_path(self, rows: list[dict]) -> list[dict]:
        messages = self._initial_messages()
        messages.extend(build_session_context(rows).to_messages())
        if self._resolve_model is not None and self.model_name is not None and has_images(messages):
            self._resolve_model(self.model_name, True)
        return messages

    def _activate_history(self, store: SessionStore, messages: list[dict], reason: str) -> None:
        """存储层写入成功后才替换上下文和保存位置。"""
        self._store = store
        self.session_name = store.name
        self.session_tags = store.tags.copy()
        if reason in ("fork", "clone"):
            self.usage_stats = store.restore_usage()
        self.messages = messages
        self._saved_count = len(messages)
        self._clear_queues()

    @contextmanager
    def _transition(self, reason: str) -> Iterator[None]:
        """同一工作区内先重启扩展，再提交历史。准备失败时恢复原会话资源。"""
        if self.extensions is None:
            yield
            return
        try:
            self.extensions.start_session(reason)
            yield
        except BaseException:
            self.extensions.start_session("resume")
            raise

    def _tree_plan(self, store: SessionStore, target: str, summarize: bool) -> tuple[list[dict], dict]:
        ancestor, entries = store.departing_entries(target)
        # 压缩节点可能包含共同祖先以前的资料。只取离开路径的原始消息。
        raw = (entry["message"] for entry in entries if entry["type"] == "message")
        departed = [message for _, message in iter_replay(raw)]
        decision = self.extensions.context_decision({
            "type": "session_before_tree", "from_id": store.leaf_id, "target_id": target,
            "common_ancestor_id": ancestor, "entries": entries, "summarize": summarize,
        }) if self.extensions else {}
        return departed, decision

    def _commit_tree(self, store: SessionStore, target: str, messages: list[dict],
                     departed: list[dict], summary: str | None) -> str | None:
        if summary and departed:
            files = collect_files(departed)
            messages.append(branch_summary_message(summary, files))
            if self.context_budget:
                estimate = estimate_context_tokens(messages, tool_definitions=self.tool_definitions, model=self.model_spec)
                if self.context_budget.exceeded(estimate.tokens):
                    raise ContextBudgetExceeded(estimate, self.context_budget, None)
            with self._transition("branch"):
                store.append_branch_summary(target, summary, files, self.usage_stats)
        else:
            with self._transition("branch"):
                store.branch(target)
        self._activate_history(store, messages, "branch")
        return store.leaf_id

    def branch(self, entry_id: str) -> None:
        """直接切换的同步入口。需要模型生成摘要时使用 navigate_tree。"""
        store = self._prepare_navigation(entry_id)
        if entry_id == store.leaf_id:
            return
        departed, decision = self._tree_plan(store, entry_id, False)
        if decision.get("cancel"):
            return
        if decision.get("summarize") or decision.get("instructions"):
            raise ValueError("扩展要求生成分支摘要，请使用异步 navigate_tree")
        messages = self._messages_for_path(store.get_branch(entry_id))
        self._commit_tree(store, entry_id, messages, departed, decision.get("summary"))

    async def navigate_tree(self, entry_id: str, *, summarize: bool = False,
                            custom_instructions: str | None = None) -> str | None:
        store = self._prepare_navigation(entry_id)
        source = store.leaf_id
        if entry_id == source:
            return None
        self._running = True
        try:
            departed, decision = self._tree_plan(store, entry_id, summarize)
            if decision.get("cancel"):
                return None
            messages = self._messages_for_path(store.get_branch(entry_id))
            summary = decision.get("summary")
            if departed and not summary and decision.get("summarize", summarize or "instructions" in decision):
                summary = await generate_branch_summary(
                    departed, request_model(self.model, self.model_options, self.retry, self.usage_stats, None),
                    context_budget=self.context_budget,
                    custom_instructions=decision.get("instructions", custom_instructions),
                )
            if store.leaf_id != source:
                raise RuntimeError("生成分支摘要期间会话位置已变化")
            return self._commit_tree(store, entry_id, messages, departed, summary)
        finally:
            self._running = False

    def fork(self, entry_id: str) -> Path:
        """复制到目标消息之前，切换到独立会话并返回新文件路径。"""
        store = self._prepare_navigation(entry_id)
        messages = self._messages_for_path(store.get_branch(entry_id)[:-1])
        with self._transition("fork"):
            target = store.fork(entry_id, model_name=self.model_name)
        self._activate_history(target, messages, "fork")
        return target.path

    def clone(self) -> Path:
        if self.leaf_id is None:
            raise ValueError("没有可复制的当前节点")
        store = self._prepare_navigation(self.leaf_id)
        assert store.leaf_id is not None
        messages = self._messages_for_path(store.get_branch())
        with self._transition("clone"):
            target = store.fork(store.leaf_id, model_name=self.model_name, include=True)
        self._activate_history(target, messages, "clone")
        return target.path

    async def switch_session(self, path: str | Path) -> None:
        """先完整准备目标会话，不向旧会话写入目标模型或历史。"""
        if self._running:
            raise RuntimeError("请等待当前任务结束后再切换会话")
        if self._store_factory is None and self._store is None:
            raise RuntimeError("切换会话需要启用持久化")
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError("请提供有效的会话路径")
        self._save_pending_messages()
        target = SessionStore.open_for_workspace(self.cwd / Path(path).expanduser(), cwd=self.cwd)
        messages = self._initial_messages() + build_session_context(target.get_branch()).to_messages()
        saved = len(messages)
        messages.extend(target.recovery_results())
        name = target.model_name or self.model_name
        selected = self.model
        if name and self._resolve_model:
            selected = self._resolve_model(name, has_images(messages))
        elif name != self.model_name:
            raise ValueError("当前会话无法解析目标模型")
        options = self._options_for(selected)
        budget = self._budget_for(selected, options)
        usage = target.restore_usage()
        self._running = True
        try:
            if self.credentials and isinstance(selected, RegisteredModel) and selected.spec.api != "custom":
                await self.credentials.resolve(selected.spec.provider)
            if self.extensions:
                self.extensions.start_session("switch")
            self.model, self.model_name = selected, name
            self.model_options, self.context_budget = options, budget
            self._store, self.session_name = target, target.name
            self.session_tags = target.tags.copy()
            self.messages, self._saved_count = messages, saved
            self.usage_stats = usage
            self._clear_queues()
        finally:
            self._running = False

    def inherit_history(self, source: "AgentSession") -> None:
        """重载后接管同一会话的历史与保存位置，系统提示由新资源构建。"""
        if self._running or source._running or self.cwd != source.cwd or self.model_name != source.model_name:
            raise RuntimeError("只能在空闲时重载同一工作区和模型")
        prefix = self._initial_messages()
        start = len(source._initial_messages())
        self.messages = [*prefix, *source.messages[start:]]
        self._saved_count = source._saved_count - start + len(prefix)
        self._store, self._memory_id = source._store, source._memory_id
        self.session_name, self.session_tags = source.session_name, source.session_tags.copy()
        self.usage_stats = source.usage_stats

    async def prepare_new_model(self, name: str, thinking: str | None = None) -> tuple[Callable, ModelOptions, ContextBudget | None]:
        """为新会话验证候选，不让旧会话的图片限制或模型记录影响新选择。"""
        if self._running or self._resolve_model is None:
            raise RuntimeError("当前无法切换模型")
        selected = self._resolve_model(name, False)
        options = self._options_for(selected)
        if thinking is not None:
            options = replace(options, thinking=thinking, thinking_budget=None)
            if isinstance(selected, RegisteredModel):
                wire_options(selected.spec, options)
        budget = self._budget_for(selected, options)
        if self.credentials and isinstance(selected, RegisteredModel) and selected.spec.api != "custom":
            await self.credentials.resolve(selected.spec.provider)
        return selected, options, budget

    async def new_with_model(self, name: str, thinking: str | None = None) -> None:
        selected, options, budget = await self.prepare_new_model(name, thinking)
        self.reset()
        self.model, self.model_name = selected, name
        self.model_options, self.context_budget = options, budget

    def reset(self) -> None:
        """开始新对话，保留初始系统提示词和当前模型、工具配置。"""
        if self._running:
            raise RuntimeError("请等待当前回复结束后再新建会话")

        with self._transition("new"):
            self._reset_history()

    def _reset_history(self) -> None:
        self._clear_queues()
        self.messages = self._initial_messages()
        # 系统提示由应用重建。新会话首次有消息时才创建文件。
        self._store = None
        if isinstance(self._store_factory, SessionFiles):
            if self._memory_id is not None:
                self._store_factory.renew()
            self._memory_id = self._store_factory.header["id"]
        else:
            self._memory_id = uuid4().hex
        self.session_name = None
        self.session_tags = []
        self.usage_stats = UsageStats()
        self._saved_count = len(self.messages)

    def _commit_tool_batch(self, history: list[dict]) -> None:
        """先保留已完成的批次，写盘失败时可按保存位置补写，无需重跑工具。"""
        self.messages = history
        self._save_pending_messages()

    def _save_pending_messages(self) -> None:
        """先补写，再移除不应重放的末尾回复。失败时保留待写消息和保存位置。"""
        self._append_pending_messages()
        if self.messages and is_failed_reply(self.messages[-1]):
            # 当次调用方仍需看到原回复，不能原地 pop。
            self.messages = self.messages[:-1]
            self._saved_count = min(self._saved_count, len(self.messages))

    def _append_pending_messages(self) -> None:
        """从第一条尚未成功写入的消息开始，写入失败时保留进度。"""
        if self._saved_count == len(self.messages):
            return
        if self._store is None:
            if self._store_factory is None:
                return
            self._store = self._store_factory()
        if self.session_tags != self._store.tags:
            self._store.set_tags(self.session_tags)
        if self.session_name is not None and self._store.name != self.session_name:
            self._store.set_name(self.session_name)

        # 首轮、/new 和显式 --model 覆盖都等到有新消息时才记录。
        if self.model_name is not None:
            self._store.append_model_change(self.model_name)
        while self._saved_count < len(self.messages):
            message = self.messages[self._saved_count]
            if "error_message" in message or "error_code" in message:
                # 服务端异常详情只在当前进程显示。
                message = message.copy()
                message.pop("error_message", None)
                message.pop("error_code", None)
            if message["role"] == "assistant":
                self._store.usage_snapshot = asdict(self.usage_stats)
            self._store.append_message(message)
            self._saved_count += 1

    def preview_compaction(self, keep_recent_tokens: int) -> dict:
        """仅读取活动分支，复用正式压缩的切点，排除系统提示和旧摘要。"""
        rows = self._store.get_branch() if self._store else []
        messages = [r["message"] for r in build_session_context(rows).replay_entries()]
        cut = find_cut_point(messages, keep_recent_tokens=keep_recent_tokens)
        estimated = sum(map(estimate_tokens, messages))
        reason = ""
        if not rows:
            reason = "会话没有已保存的历史" if self._store_factory else "此会话未启用持久化"
        elif rows[-1]["type"] == "compaction":
            reason = "这个分支刚刚压缩过，继续对话后再试"
        elif estimated < keep_recent_tokens:
            reason = f"当前历史约 {estimated:,} tokens，少于保留目标 {keep_recent_tokens:,}"
        elif cut is None:
            reason = "保留最近消息和完整工具调用后，没有更早的记录可压缩"
        removed = cut.first_kept_index if cut and not reason else 0
        return {"estimated": estimated, "keep": keep_recent_tokens, "removed": removed,
                "retained": len(messages) - removed, "retainedTokens": sum(map(estimate_tokens, messages[removed:])),
                "reason": reason}

    async def compact(
        self, *, keep_recent_tokens: int = 20_000, custom_instructions: str | None = None,
    ) -> str | None:
        """压缩当前已保存分支，返回新节点 ID。没有可压缩前缀时返回 None。"""
        if self._running:
            raise RuntimeError("请等待当前任务结束后再压缩")
        if type(keep_recent_tokens) is not int or keep_recent_tokens <= 0:
            raise ValueError("保留的 token 数必须为正整数")
        self._running = True
        try:
            self._save_pending_messages()
            if self._store is None and len(self.messages) > self._saved_count:
                raise RuntimeError("持久化压缩需要启用会话存储")
            return await self._compact_saved(keep_recent_tokens, custom_instructions=custom_instructions)
        finally:
            self._running = False

    async def _compact_saved(
        self, keep_recent_tokens: int, *, custom_instructions: str | None = None,
        pending: list[dict] | None = None, on_event: Callable[[dict], None] | None = None,
        request_budget: ContextBudget | None = None,
    ) -> str | None:
        """仅压缩已落盘部分。自动模式下 pending 为尚未发送的输入，可能为空列表。"""
        store = self._store
        if store is None:
            return None
        rows = store.get_branch()
        if not rows or rows[-1]["type"] == "compaction":
            return None
        context = build_session_context(rows)
        entries = context.replay_entries()
        messages = self._initial_messages()
        messages.extend(entry["message"] for entry in entries)
        plan = prepare_compaction(
            messages, keep_recent_tokens=keep_recent_tokens,
            previous_summary=context.summary, tool_definitions=self.tool_definitions, model=self.model_spec,
        )
        if plan is None:
            return None

        if context.summary is not None:
            # 连续压缩时，估算需要包含上一次摘要的提示文本及文件清单。
            projected = [*plan.system_messages, *context.to_messages()]
            estimate = estimate_context_tokens(projected, tool_definitions=self.tool_definitions, model=self.model_spec)
            plan = replace(plan, tokens_before=estimate.tokens)

        kept = entries[-len(plan.kept_messages):]
        removed = entries[:-len(kept)]
        previous_files = [row["files"] for row in removed if "files" in row]
        if context.files:
            previous_files.append(context.files)
        files = collect_files([row["message"] for row in removed], previous_files)
        budget = request_budget or self.context_budget
        if pending is not None and budget is not None:
            # 即使无摘要也放不下时，跳过无效的模型调用。
            minimum = estimate_context_tokens([*plan.system_messages, *pending], tool_definitions=self.tool_definitions)
            if budget.exceeded(minimum.tokens):
                return None

        node_id = None
        if on_event is not None:
            on_event({"type": "auto_compaction_start", "tokens_before": plan.tokens_before})
        try:
            decision = self.extensions.context_decision({
                "type": "session_before_compact", "plan": asdict(plan), "files": files,
                "first_kept_entry_id": kept[0]["id"], "automatic": pending is not None,
                "instructions": custom_instructions,
            }) if self.extensions else {}
            if decision.get("cancel"):
                return None
            summary = decision.get("summary") or await generate_summary(
                plan, request_model(self.model, self.model_options, self.retry, self.usage_stats, on_event),
                context_budget=self.context_budget, custom_instructions=decision.get("instructions", custom_instructions),
            )
            if store.leaf_id != rows[-1]["id"]:
                raise RuntimeError("摘要生成期间会话位置已变化")
            rebuilt = plan.system_messages + SessionContext.after_compaction(summary, kept, files).to_messages()
            if budget is not None:
                estimate = estimate_context_tokens([*rebuilt, *(pending or [])], tool_definitions=self.tool_definitions,
                                                   model=self.model_spec)
                if budget.exceeded(estimate.tokens):
                    raise ContextBudgetExceeded(estimate, budget, None)
            node_id = store.append_compaction(summary, kept[0]["id"], plan.tokens_before,
                                              files=files, usage=self.usage_stats)
            self.messages = rebuilt
            self._saved_count = len(rebuilt)
            return node_id
        except Exception as error:
            if self.extensions:
                self.extensions.emit({"type": "session_compact_failed", "error_type": type(error).__name__,
                                      "automatic": pending is not None, "leaf_id": store.leaf_id})
            raise
        finally:
            if on_event is not None:
                on_event({"type": "auto_compaction_end", "node_id": node_id})

    async def prompt(
        self,
        text: str,
        *,
        images: list[dict[str, str]] | None = None,
        file_context: FileContext | None = None,
        on_event: Callable[[dict], None] | None = None,
        stream_text: bool = True,
        options: ModelOptions | dict | None = None,
    ) -> list[dict]:
        if self._running:
            raise RuntimeError("当前会话正在处理上一条输入，请使用 steer() 或 follow_up() 排队")

        if images and self.model_spec is not None:
            require_image_input(self.model_name or self.model_spec.model_id, self.model_spec.input_types)
        api = self.extensions
        if api is not None:
            observer = on_event
            stream_text = stream_text and observer is not None

            def forward(event: dict) -> None:
                api.emit(event)
                if observer is not None:
                    observer(event)

            on_event = forward

        self._running = True
        try:
            with event_scope(on_event, "agent") as end:
                history = await self._prompt(text, images, on_event, stream_text, self.model_options.merge(options),
                                             file_context)
                if on_event is not None:
                    end.update(AgentResult.from_history(history).end_event())
                return history
        finally:
            self._running = False

    async def _prompt(
        self, text: str, images: list[dict[str, str]] | None,
        on_event: Callable[[dict], None] | None, stream_text: bool, options: ModelOptions,
        file_context: FileContext | None = None,
    ) -> list[dict]:
        api = self.extensions
        mcp_command = is_mcp_command(text)
        mcp = self.mcp if mcp_command else None
        if mcp_command and mcp is None:
            raise ValueError("未配置 MCP 服务，请指定 --mcp-config 或 mcp_servers")
        if mcp is not None and (images or file_context):
            raise ValueError("MCP 命令只接受文本参数")
        expand_mcp = mcp is not None and text.split(maxsplit=1)[0] == "/mcp-prompt"
        command = api.command_for(text) if api else None
        if command is not None or (mcp is not None and not expand_mcp):
            if images or file_context:
                raise ValueError("扩展命令只接受文本参数")
            with event_scope(on_event, "message") as end:
                output: str | Awaitable[str]
                if mcp is not None:
                    output = await mcp.preview(text)
                else:
                    assert command is not None
                    handler, args = command
                    try:
                        output = handler(args)
                        if inspect.isawaitable(output):
                            output = await output
                    except Exception as error:
                        raise RuntimeError(f"扩展命令 {text.split(maxsplit=1)[0]} 执行失败（{type(error).__name__}）") from error
                if not isinstance(output, str):
                    raise ValueError("扩展命令必须返回文本")
                if on_event is not None:
                    if stream_text:
                        on_event({"type": "text_delta", "delta": output})
                    else:
                        end["text"] = output
                    on_event({"type": "message_update", "characters": len(output)})
                end["stop_reason"] = "stop"
                # 直接交给输出层，不把本地命令及结果写入模型历史。
                return [*self.messages, {"role": "assistant", "content": [{"type": "text", "text": output}],
                                         "stop_reason": "stop"}]

        budget = self.context_budget
        if options.max_output_tokens != self.model_options.max_output_tokens:
            budget = self._budget_for(self.model, options)

        async def compact_context(history: list[dict], completed_count: int) -> list[dict] | None:
            if budget is None:
                return None
            # 首次调用前只有旧历史已确认，工具回填后则以刚完成的那一步为界。
            pending = history[completed_count or len(self.messages):]
            if completed_count:
                self.messages = history[:completed_count]
                self._save_pending_messages()
            node_id = await self._compact_saved(budget.auto_keep_tokens, pending=pending, on_event=on_event,
                                                request_budget=budget)
            return [*self.messages, *pending] if node_id is not None else None

        try:
            # 外部模板可能包含多条示例对话，按原角色传递，不递归执行正文中的命令。
            inputs = await mcp.expand(text) if mcp is not None else [self._user_message(text, images)]
            if file_context:
                block = inputs[0]["content"][0]
                inputs[0].update(prompt_length=len(block["text"]), file_names=file_context.names.copy())
                block["text"] += "\n\n" + file_context.text
            # 如果上一次写入失败，先补齐历史，避免重跑模型和工具。
            self._save_pending_messages()
            history = await run_agent(
                [*self.messages, *inputs],
                request_model(self.model, options, self.retry, self.usage_stats, on_event),
                self.tools,
                tool_execution=self.tool_execution,
                tool_definitions=self.tool_definitions,
                on_event=on_event,
                stream_text=stream_text,
                get_steering_message=self._take_steering,
                get_follow_up_message=self._take_follow_up,
                context_budget=budget,
                model_spec=self.model_spec,
                compact_context=compact_context if self._store is not None or self._store_factory is not None else None,
                extensions=api,
                on_tool_batch_completed=self._commit_tool_batch,
                emit_agent_events=False,
            )
            self.messages = history
            self._save_pending_messages()
            return history
        except ContextBudgetExceeded as error:
            if error.completed_history is not None:
                self.messages = error.completed_history
                self._save_pending_messages()
            raise
        finally:
            self._clear_queues()
