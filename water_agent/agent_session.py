import inspect
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal

from water_agent.agent.events import event_scope
from water_agent.agent.loop import run_agent
from water_agent.agent.messages import has_images, is_failed_reply
from water_agent.agent.result import AgentResult
from water_agent.compaction import (
    ContextBudget, ContextBudgetExceeded, estimate_context_tokens, generate_summary, prepare_compaction,
)
from water_agent.prompt_templates import PromptTemplate
from water_agent.extensions import ExtensionAPI
from water_agent.mcp_context import McpContext, is_mcp_command
from water_agent.providers.auth import CredentialResolver
from water_agent.model_requests import RetryPolicy, request_model
from water_agent.providers.options import ModelOptions, wire_options
from water_agent.usage import UsageStats
from water_agent.providers.model_registry import ModelSpec, RegisteredModel, require_image_input
from water_agent.resources import expand_user_input
from water_agent.session_store import SessionContext, SessionStore, build_session_context
from water_agent.skills import Skill, format_skills_for_prompt


class AgentSession:
    def __init__(
        self,
        model,
        tools,
        *,
        model_name: str | None = None,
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

    @property
    def requires_images(self) -> bool:
        return has_images(self.messages)

    @property
    def model_spec(self) -> ModelSpec | None:
        return self.model.spec if isinstance(self.model, RegisteredModel) else None

    def _budget_for(self, model: Callable) -> ContextBudget | None:
        """每次从原始设置计算，切回大窗口时不会沿用小窗口的限制。"""
        budget = self._budget_override
        window = model.spec.context_window if isinstance(model, RegisteredModel) else None
        if window is None:
            return budget
        if budget is None:
            return ContextBudget(window, auto_compact=self._auto_compact)
        if budget.context_window > window:
            return replace(budget, context_window=window)
        return budget

    def set_thinking(self, level: str, budget: int | None = None) -> None:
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
        options = self.model_options
        if isinstance(selected, RegisteredModel):
            try:
                wire_options(selected.spec, options)
            except ValueError:
                options = replace(options, thinking=None, thinking_budget=None)
                wire_options(selected.spec, options)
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
        if reason == "fork":
            self.usage_stats = store.restore_usage()
        self.messages = messages
        self._saved_count = len(messages)
        self._clear_queues()
        if self.extensions is not None:
            self.extensions.start_session(reason)

    def branch(self, entry_id: str) -> None:
        """在两轮提问之间切换到指定消息，下一轮从该节点续写。"""
        store = self._prepare_navigation(entry_id)
        if entry_id == store.leaf_id:
            return
        messages = self._messages_for_path(store.get_branch(entry_id))
        store.branch(entry_id)
        self._activate_history(store, messages, "branch")

    def fork(self, entry_id: str) -> Path:
        """复制到目标消息之前，切换到独立会话并返回新文件路径。"""
        store = self._prepare_navigation(entry_id)
        messages = self._messages_for_path(store.get_branch(entry_id)[:-1])
        target = store.fork(entry_id, model_name=self.model_name)
        self._activate_history(target, messages, "fork")
        return target.path

    def reset(self) -> None:
        """开始新对话，保留初始系统提示词和当前模型、工具配置。"""
        if self._running:
            raise RuntimeError("请等待当前回复结束后再新建会话")

        self._clear_queues()
        self.messages = self._initial_messages()
        # 系统提示由应用重建。新会话首次有消息时才创建文件。
        self._store = None
        self.usage_stats = UsageStats()
        self._saved_count = len(self.messages)
        if self.extensions is not None:
            self.extensions.start_session("new")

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
            previous_summary=context.summary, tool_definitions=self.tool_definitions,
        )
        if plan is None:
            return None

        kept = entries[-len(plan.kept_messages):]
        budget = self.context_budget
        if pending is not None and budget is not None:
            # 即使无摘要也放不下时，跳过无效的模型调用。
            minimum = estimate_context_tokens([*plan.system_messages, *pending], tool_definitions=self.tool_definitions)
            if budget.exceeded(minimum.tokens):
                return None

        node_id = None
        if on_event is not None:
            on_event({"type": "auto_compaction_start", "tokens_before": plan.tokens_before})
        try:
            summary = await generate_summary(
                plan, request_model(self.model, self.model_options, self.retry, self.usage_stats, on_event),
                context_budget=budget, custom_instructions=custom_instructions,
            )
            if store.leaf_id != rows[-1]["id"]:
                raise RuntimeError("摘要生成期间会话位置已变化")
            rebuilt = plan.system_messages + SessionContext.after_compaction(summary, kept).to_messages()
            if pending is not None and budget is not None:
                estimate = estimate_context_tokens([*rebuilt, *pending], tool_definitions=self.tool_definitions)
                if budget.exceeded(estimate.tokens):
                    raise ContextBudgetExceeded(estimate, budget, None)
            store.usage_snapshot = asdict(self.usage_stats)
            node_id = store.append_compaction(summary, kept[0]["id"], plan.tokens_before)
            self.messages = rebuilt
            self._saved_count = len(rebuilt)
            return node_id
        finally:
            if on_event is not None:
                on_event({"type": "auto_compaction_end", "node_id": node_id})

    async def prompt(
        self,
        text: str,
        *,
        images: list[dict[str, str]] | None = None,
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
                history = await self._prompt(text, images, on_event, stream_text, self.model_options.merge(options))
                if on_event is not None:
                    end.update(AgentResult.from_history(history).end_event())
                return history
        finally:
            self._running = False

    async def _prompt(
        self, text: str, images: list[dict[str, str]] | None,
        on_event: Callable[[dict], None] | None, stream_text: bool, options: ModelOptions,
    ) -> list[dict]:
        api = self.extensions
        mcp_command = is_mcp_command(text)
        mcp = self.mcp if mcp_command else None
        if mcp_command and mcp is None:
            raise ValueError("未配置 MCP 服务，请指定 --mcp-config 或 mcp_servers")
        if mcp is not None and images:
            raise ValueError("MCP 命令只接受文本参数")
        expand_mcp = mcp is not None and text.split(maxsplit=1)[0] == "/mcp-prompt"
        command = api.command_for(text) if api else None
        if command is not None or (mcp is not None and not expand_mcp):
            if images:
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

        async def compact_context(history: list[dict], completed_count: int) -> list[dict] | None:
            if budget is None:
                return None
            # 首次调用前只有旧历史已确认，工具回填后则以刚完成的那一步为界。
            pending = history[completed_count or len(self.messages):]
            if completed_count:
                self.messages = history[:completed_count]
                self._save_pending_messages()
            node_id = await self._compact_saved(budget.auto_keep_tokens, pending=pending, on_event=on_event)
            return [*self.messages, *pending] if node_id is not None else None

        try:
            # 外部模板可能包含多条示例对话，按原角色传递，不递归执行正文中的命令。
            inputs = await mcp.expand(text) if mcp is not None else [self._user_message(text, images)]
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
