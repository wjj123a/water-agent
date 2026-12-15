import asyncio
from pathlib import Path
from uuid import uuid4

from water_agent.agent.result import AgentResult
from water_agent.coding_agent.compaction import estimate_context_tokens
from water_agent.coding_agent.config.live_settings import LiveSettings
from water_agent.coding_agent.context.attachments import FileContext, process_file_arguments
from water_agent.coding_agent.mcp.context import MCP_COMMANDS
from water_agent.coding_agent.models.preferences import ModelChoices
from water_agent.coding_agent.modes.gui import mentions, packages
from water_agent.coding_agent.modes.gui.presentation import history, transcript
from water_agent.coding_agent.session.store import SessionStore, validate_session_name, validate_tags
from water_agent.coding_agent.session.tree import build_tree_rows


def required(data: dict, field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("请填写有效内容")
    return value


class Desktop:
    """UI 在同一个 asyncio 循环中访问会话。生成期间只返回轻量的展示增量。"""

    def __init__(self, live: LiveSettings, directory: Path | None, *, stream: bool = True):
        self.live = live
        self.choices = ModelChoices(live)
        self._initialized = False
        self.directory = directory
        self.task: asyncio.Task | None = None
        self.stream_text = stream
        self.finished_tools: list[dict] = []
        self.files: dict[str, Path] = {}
        self.references: dict[str, str] = {}
        self.stream = self.pending = self.status = self.error = self.draft = self.notice = ""
        self.progress: dict[str, str] = {}
        self.lock = asyncio.Lock()

    @property
    def busy(self) -> bool:
        return self.task is not None and not self.task.done()

    def attach(self, paths: list[Path], *, reference: str | None = None) -> list[dict]:
        if len(paths) + len(self.files) > 8:
            raise ValueError("最多添加 8 个附件")
        chosen = {uuid4().hex: path.resolve(strict=True) for path in paths}
        for key, path in chosen.items():
            if reference is not None:
                self.references[key] = reference + ("/" if path.is_dir() else "")
            elif not path.is_file() or path.stat().st_size > 10 * 1024 * 1024:
                raise ValueError("请选择小于 10 MiB 的普通文件")
        self.files.update(chosen)
        return self._chips(chosen)

    def _chips(self, files: dict[str, Path]) -> list[dict]:
        return [{"id": key, "name": "@" + self.references[key] if key in self.references else path.name}
                for key, path in files.items()]

    def _commands(self) -> list[dict]:
        session = self.live.session
        items = [{"name": "/skill:" + name, "hint": item.description, "group": "技能"}
                 for name, item in session.skills.items()]
        items.extend({"name": "/" + name, "hint": item.description, "group": "模板"}
                     for name, item in session.prompt_templates.items())
        if session.extensions:
            items.extend({"name": "/" + name, "hint": "运行扩展命令", "group": "扩展"}
                         for name in session.extensions.commands)
        if session.mcp:
            items.extend({"name": "/" + name, "hint": "查看或调用 MCP 资源", "group": "MCP"}
                         for name in sorted(MCP_COMMANDS))
        return items

    def event(self, event: dict) -> None:
        kind = event["type"]
        if kind == "text_delta":
            self.stream += event["delta"]
            self.status = "正在回复"
        elif kind == "turn_start":
            self.status = "正在思考"
        elif kind == "tool_execution_start":
            self.progress[event["tool_call_id"]] = event["tool_name"]
        elif kind == "tool_execution_update":
            detail = "".join(block["text"] for block in event["partial_result"])
            self.progress[event["tool_call_id"]] = event["tool_name"] + "  " + detail[-160:]
        elif kind == "tool_execution_end":
            self.progress.pop(event["tool_call_id"], None)
            self.status = event["tool_name"] + ("  执行失败" if event["is_error"] else "  已完成")
        elif kind == "turn_end" and event.get("stop_reason") == "tool_use":
            messages = self.live.session.messages
            for index in range(len(messages) - 1, -1, -1):
                if messages[index]["role"] == "assistant":
                    self.finished_tools.extend(row for row in transcript(messages[index:]) if row["role"] == "tool")
                    break
        elif kind == "auto_retry_start":
            self.status = f"即将重试  {event['attempt']}/{event['max_attempts']}"
        elif kind == "auto_compaction_start":
            self.status = "正在整理上下文"

    async def _run(self, text: str, paths: list[str], refs: list[str]) -> None:
        session = self.live.session
        try:
            prefix, images = await asyncio.to_thread(process_file_arguments, paths, cwd=session.cwd) if paths else ("", [])
            if refs:
                extra, pictures = await asyncio.to_thread(mentions.expand, session.cwd, refs)
                prefix += extra
                images.extend(pictures)
            names = [Path(p).name for p in paths] + ["@" + ref for ref in refs]
            context = FileContext(prefix, names) if names else None
            result = await session.prompt(text, images=images, file_context=context, on_event=self.event,
                                          stream_text=self.stream_text)
            answer = AgentResult.from_history(result)
            if answer.error:
                self.error = answer.error
                if not answer.text:
                    self.draft = text
            elif result is not session.messages and answer.text:
                self.notice = answer.text
            if not self.draft:
                self.files.clear()
                self.references.clear()
        except asyncio.CancelledError:
            self.notice = "已停止生成"
        except Exception as error:
            self.error, self.draft = str(error), text
        finally:
            self.progress.clear()
            self.finished_tools.clear()
            self.stream = self.pending = self.status = ""

    async def close(self) -> None:
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None

    async def _compact(self, keep: int, focus: str | None) -> None:
        try:
            node = await self.live.session.compact(keep_recent_tokens=keep, custom_instructions=focus)
            self.notice = "已压缩历史" if node else "压缩已取消，历史未改变"
        except asyncio.CancelledError:
            self.notice = "已停止压缩"
        except Exception as error:
            self.error = str(error)
        finally:
            self.pending = self.status = ""

    async def state(self, tool_offset: int = 0, *, full: bool = False) -> dict:
        await self._initialize()
        if self.busy and not full:
            return {"busy": True, "pending": self.pending, "stream": self.stream,
                    "tools": self.finished_tools[tool_offset:],
                    "status": " · ".join(self.progress.values()) or self.status}
        session = self.live.session
        sessions = await asyncio.to_thread(history, self.directory, session.cwd)
        title = session.session_name or next((r["title"] for r in sessions if r["id"] == session.session_id), None)
        rows = build_tree_rows(session.get_tree(), session.leaf_id)
        model = session.model_spec
        model_key = f"{model.provider}/{model.model_id}" if model else session.model_name
        policy = session.compaction_options
        overrides = policy.get("modelOverrides", {})
        settings = {**policy, **overrides.get(model_key, {})}
        options = session.model_options
        picker = self.choices.picker()
        context = estimate_context_tokens(session.messages, model=model, tool_definitions=session.tool_definitions)
        snapshot = {
            "busy": False, "id": session.session_id, "cwd": str(session.cwd), "folder": session.cwd.name,
            "title": title or ("当前会话" if session.get_last_assistant_text() else "新会话"),
            "tags": session.session_tags, "sessions": sessions, "saved": bool(session.session_file),
            "persistent": self.directory is not None, "trusted": self.live.trusted,
            "messages": await asyncio.to_thread(transcript, session.messages),
            "tree": [{"id": key, "label": label, "current": key == session.leaf_id} for key, label in rows],
            "model": session.model_name, "models": [m["name"] for m in picker["items"]], "modelPicker": picker,
            "thinking": session.model_options.thinking, "levels": list(model.thinking_levels) if model else [],
            "tools": list(session.tools), "theme": self.live.resources.theme,
            "activePackages": packages.active_names(self.live),
            "commands": self._commands(), "attachments": self._chips(self.files),
            "options": {"temperature": options.temperature, "max_output_tokens": options.max_output_tokens,
                        "top_p": options.top_p},
            "compaction": {"model": model_key, "overridden": model_key in overrides,
                           "enabled": policy.get("enabled", True), "keep": session.keep_recent_tokens,
                           "reserve": settings.get("reserveTokens", 0),
                           "globalKeep": policy.get("keepRecentTokens", 20_000),
                           "globalReserve": policy.get("reserveTokens", 0),
                           "auto": session.context_budget.auto_compact if session.context_budget else False},
            "stats": session.get_session_stats(), "context": context.tokens,
            "window": session.context_budget.context_window if session.context_budget else None,
            "error": self.error, "draft": self.draft, "notice": self.notice, "hasFiles": bool(self.files),
        }
        if self.busy:
            snapshot["running"] = await self.state()
        self.error = self.draft = self.notice = ""
        return snapshot

    async def _initialize(self) -> None:
        if not self._initialized:
            self.notice = await self.choices.new(startup=True)
            self.notice = getattr(self.live, "package_warning", "") or self.notice
            self._initialized = True

    async def command(self, data: dict, *, active_models: set[str] | None = None) -> dict:
        async with self.lock:
            await self._initialize()
            if data.get("type") in ("provider_save", "provider_delete", "provider_discover"):
                active = {self.live.session.model_name or "", *(active_models or set())}
                return await self._provider(data, active)
            return await self._command(data)

    async def _provider(self, data: dict, active: set[str]) -> dict:
        session = self.live.session
        if self.busy or not self.choices.dynamic or not session.credentials:
            raise ValueError("当前会话忙碌或已限定模型目录，暂不能管理提供商")
        store = session.credentials.custom
        if data["type"] == "provider_discover":
            return {"ids": await store.discover(data)}
        if data["type"] == "provider_delete":
            provider = required(data, "id")
            self.choices.check_provider_defaults(provider, [])
            await asyncio.to_thread(store.delete, provider, active)
            self.notice = "已删除自定义提供商和该连接的密钥"
            return await self.state()
        if data.get("id"):
            self.choices.check_provider_defaults(required(data, "id"), data.get("models", []))
        info = await asyncio.to_thread(store.save, data, active)
        self.notice = "已保存 " + info["name"]
        return {**await self.state(), "savedProvider": info["id"]}

    async def _command(self, data: dict) -> dict:
        kind = required(data, "type")
        session = self.live.session
        if kind in ("sync", "state"):
            offset = data.get("toolOffset", 0)
            if type(offset) is not int or offset < 0:
                raise ValueError("无效工具游标")
            return await self.state(offset)
        if kind == "cancel":
            await self.close()
            return await self.state()
        if kind == "suggest":
            query = data.get("query", "")
            if not isinstance(query, str) or len(query) > 512:
                raise ValueError("文件名过长")
            return {"items": await asyncio.to_thread(mentions.search, session.cwd, query)}
        if self.busy:
            raise RuntimeError("请先停止当前任务")
        if kind == "package_list":
            return packages.catalog(self.live)
        if kind in ("package_apply", "package_forget"):
            selection = self.live.resources.package_selection
            if not selection or (kind == "package_apply" and "selected" not in data):
                raise ValueError("无效的资源包选择")
            active = self.live.resources.packages.active
            if kind == "package_forget":
                selection.forget(Path(required(data, "path")), active)
                return packages.catalog(self.live)
            profile = selection.choose(data["selected"], data.get("confirmed"), active)
            self.notice = await self.live.apply("/reload", package_profile=profile)
            return await self.state()
        if kind == "prompt":
            text = required(data, "text")
            keys = data.get("files", [])
            if (not isinstance(keys, list) or len(keys) > 8
                    or not all(isinstance(k, str) and k in self.files for k in keys) or len(set(keys)) != len(keys)):
                raise ValueError("请重新选择附件")
            paths = [str(self.files[k]) for k in keys if k not in self.references]
            refs = [self.references[k] for k in keys if k in self.references]
            self.pending, self.status = text, "正在思考"
            self.task = asyncio.create_task(self._run(text, paths, refs))
        elif kind == "mention":
            relative = required(data, "path")
            path = mentions.checked(session.cwd, relative)
            if path in self.files.values():
                raise ValueError("该文件或目录已添加")
            return {"files": self.attach([path], reference=relative)}
        elif kind == "remove_file":
            self.files.pop(required(data, "id"), None)
            self.references.pop(data["id"], None)
            return {}
        elif kind == "new":
            self.notice = await self.choices.new()
        elif kind == "switch":
            if self.directory is None:
                raise ValueError("未启用历史会话")
            key = required(data, "id")
            options = SessionStore.list_sessions(self.directory, cwd=session.cwd)
            chosen = next((item for item in options if item.session_id == key), None)
            if not chosen:
                raise ValueError("当前工作区没有该会话")
            await session.switch_session(SessionStore.open_selected(chosen, cwd=session.cwd).path)
        elif kind == "rename":
            name = validate_session_name(data.get("name"))
            tags = validate_tags(data.get("tags", session.session_tags))
            session.set_session_name(name)
            session.set_session_tags(tags)
        elif kind == "model":
            self.notice = await self.choices.switch(required(data, "name"))
        elif kind in ("model_add", "model_remove", "model_default", "models_refresh", "model_favorite"):
            self.notice = await self.choices.update(data)
        elif kind == "thinking":
            session.set_thinking(None if "level" in data and data["level"] is None else required(data, "level"))
        elif kind == "branch":
            await session.navigate_tree(required(data, "id"))
        elif kind == "fork":
            session.fork(required(data, "id"))
        elif kind == "clone":
            session.clone()
        elif kind in ("compact", "compact_preview"):
            keep = data.get("keep", session.keep_recent_tokens)
            preview = session.preview_compaction(keep)
            if kind == "compact_preview":
                return preview
            self.notice = preview["reason"]
            if not self.notice:
                focus = required(data, "focus") if data.get("focus") else None
                self.pending = "压缩较早的对话"
                self.status = f"正在整理 {preview['removed']} 条消息"
                self.task = asyncio.create_task(self._compact(keep, focus))
                await asyncio.sleep(0)
        elif kind == "compaction_settings":
            scope = required(data, "scope")
            if scope != "reset" and not all(field in data for field in ("enabled", "keep", "reserve")):
                raise ValueError("请填写完整的压缩设置")
            self.live.save_compaction(scope, data.get("enabled", True), data.get("keep", 20000), data.get("reserve", 0))
            self.notice = "已更新压缩设置"
        elif kind == "option":
            key, value = required(data, "name"), required(data, "value")
            if key not in ("temperature", "top_p", "max_output_tokens") or len(value.split()) != 1:
                raise ValueError("无效模型参数")
            self.notice = await self.live.apply(f"/settings {key} {value}" + (" --save" if data.get("save") else ""))
        elif kind in ("theme", "trust", "reload"):
            cmd = "/reload"
            if kind == "theme":
                theme = required(data, "name")
                if theme not in ("light", "dark", "system"):
                    raise ValueError("无效主题")
                cmd = f"/settings theme {theme} --save"
            if kind == "trust":
                choice = required(data, "choice")
                if choice not in ("once", "always", "off", "revoke"):
                    raise ValueError("无效信任选择")
                cmd = "/trust " + choice
            self.notice = await self.live.apply(cmd)
        else:
            raise ValueError("未知窗口操作")
        if kind in ("new", "switch", "branch", "fork", "clone"):
            self.files.clear()
            self.references.clear()
        return await self.state()
