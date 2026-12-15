"""扩展注册表仅属于一次应用上下文，不在进程全局保存处理器。"""

import inspect
import re
import sys
from collections.abc import Awaitable, Callable
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import Literal

from water_agent.agent.messages import validate_text_result
from water_agent.coding_agent.resources.prompt_templates import is_reserved_command
from water_agent.coding_agent.tools.registry import BUILTIN_TOOL_NAMES

Tool = Callable[..., Awaitable[list[dict]]]
Command = Callable[[str], str | Awaitable[str]]
Provider = Callable[[str, list[dict]], Callable]
Handler = Callable[[dict], object]


def _check_registration(name: str, handler: Callable, registered: dict) -> None:
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
        raise ValueError(f"无效的扩展名称 {name!r}")
    if name in registered:
        raise ValueError(f"扩展名称重复 {name}")
    if not callable(handler):
        raise TypeError(f"{name} 的处理器必须可调用")


class ExtensionAPI:
    def __init__(self, cwd: Path):
        self.cwd = cwd
        self.tools: dict[str, tuple[dict, Tool]] = {}
        self.sequential_tools: set[str] = set()
        self.source: Path | None = None
        self.origins: dict[tuple[str, str], Path] = {}
        self.hook_sources: dict[object, tuple[str, Path]] = {}
        self.validators: dict[str, Callable[[object], dict]] = {}
        self.commands: dict[str, Command] = {}
        self.providers: dict[str, Provider] = {}
        self._handlers: dict[str, dict[object, Handler]] = {}
        self._resources = ExitStack()
        self._session: ExitStack | None = None

    def register_tool(
        self, definition: dict, execute: Tool, *, validator: Callable[[object], dict] | None = None,
        execution_mode: Literal["parallel", "sequential"] = "parallel",
    ) -> None:
        name = definition.get("name", "")
        _check_registration(name, execute, self.tools)
        if name in BUILTIN_TOOL_NAMES:
            raise ValueError(f"不能覆盖内置工具 {name}")
        params = definition.get("parameters")
        if not isinstance(params, dict) or params.get("type") != "object":
            raise ValueError(f"{name} 需要 object 类型的 parameters")
        if execution_mode not in ("parallel", "sequential"):
            raise ValueError(f"{name} 的 execution_mode 必须是 parallel 或 sequential")
        self.tools[name] = deepcopy(definition), execute
        if self.source is not None:
            self.origins["tools", name] = self.source
        if execution_mode == "sequential":
            self.sequential_tools.add(name)
        if validator is not None:
            self.validators[name] = validator

    def register_command(self, name: str, handler: Command) -> None:
        _check_registration(name, handler, self.commands)
        if is_reserved_command(name):
            raise ValueError(f"不能覆盖内置命令 /{name}")
        self.commands[name] = handler
        if self.source is not None:
            self.origins["commands", name] = self.source

    def register_provider(self, name: str, factory: Provider) -> None:
        _check_registration(name, factory, self.providers)
        if name == "openai":
            raise ValueError("不能覆盖内置提供方 openai")
        self.providers[name] = factory
        if self.source is not None:
            self.origins["providers", name] = self.source

    def on(self, event: str, handler: Handler) -> Callable[[], None]:
        if not callable(handler) or inspect.iscoroutinefunction(handler):
            raise TypeError("扩展事件处理器必须为同步函数")
        handlers = self._handlers.setdefault(event, {})
        key = object()
        handlers[key] = handler
        if self.source is not None:
            self.hook_sources[key] = (event, self.source)

        def unsubscribe() -> None:
            handlers.pop(key, None)
            self.hook_sources.pop(key, None)

        return unsubscribe

    def on_close(self, callback: Callable[[], None]) -> None:
        if not callable(callback) or inspect.iscoroutinefunction(callback):
            raise TypeError("扩展清理函数必须为同步函数")
        self._resources.callback(callback)

    def emit(self, event: dict) -> None:
        for handler in tuple(self._handlers.get(event["type"], {}).values()):
            # 观察者失败时仍须保存已执行的工具结果，避免下一轮重复执行。
            try:
                handler(deepcopy(event))
            except Exception as error:
                print(f"扩展监听 {event['type']} 失败（{type(error).__name__}）", file=sys.stderr)

    def context_decision(self, event: dict) -> dict:
        """按注册顺序读取决策。每个钩子只获得副本，第一个明确决定生效。"""
        kind = event["type"]
        allowed = {"cancel", "summary", "instructions"}
        if kind == "session_before_tree":
            allowed.add("summarize")
        for handler in tuple(self._handlers.get(kind, {}).values()):
            try:
                result = handler(deepcopy(event))
            except Exception as error:
                raise RuntimeError(f"扩展 {kind} 执行失败（{type(error).__name__}）") from error
            if result is None:
                continue
            if inspect.iscoroutine(result):
                result.close()
            if not isinstance(result, dict) or len(result) != 1 or not allowed.issuperset(result):
                raise ValueError(f"扩展 {kind} 返回了无效的决策")
            key, value = next(iter(result.items()))
            if key in ("cancel", "summarize"):
                if type(value) is not bool:
                    raise ValueError(f"扩展 {kind} 的 {key} 必须为布尔值")
                if key == "cancel" and not value:
                    continue
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"扩展 {kind} 的 {key} 必须为非空文本")
            return result.copy()
        return {}

    def start_session(self, reason: str) -> None:
        # 切换文件时先准备目标资源。任一初始化失败，只释放已准备的部分。
        if reason != "switch":
            self.end_session(reason)
        with ExitStack() as prepared:
            for handler in tuple(self._handlers.get("session_start", {}).values()):
                cleanup = handler({"type": "session_start", "reason": reason})
                if callable(cleanup):
                    prepared.callback(cleanup)
            if reason == "switch":
                self.end_session(reason)
            self._session = prepared.pop_all()

    def end_session(self, reason: str) -> None:
        if self._session is None:
            return
        resources, self._session = self._session, None
        with resources:
            self.emit({"type": "session_shutdown", "reason": reason})

    def close(self) -> None:
        try:
            with self._resources:
                self.end_session("close")
        finally:
            self._handlers.clear()
            self.origins.clear()
            self.hook_sources.clear()
            self.commands.clear()
            self.tools.clear()
            self.sequential_tools.clear()
            self.validators.clear()
            self.providers.clear()

    def check_call(self, identity: dict, arguments: dict) -> None:
        for handler in tuple(self._handlers.get("tool_call", {}).values()):
            decision = handler({"type": "tool_call", **identity, "arguments": deepcopy(arguments)})
            if isinstance(decision, dict) and decision.get("block"):
                raise ValueError(decision.get("reason") or "工具调用被扩展阻止")

    def process_result(self, identity: dict, content: list[dict], is_error: bool) -> list[dict]:
        for handler in tuple(self._handlers.get("tool_result", {}).values()):
            update = handler({"type": "tool_result", **identity, "content": deepcopy(content), "is_error": is_error})
            if isinstance(update, dict) and "content" in update:
                content = validate_text_result(update["content"])
        return content

    def command_for(self, text: str) -> tuple[Command, str] | None:
        if text.startswith("/"):
            command, *args = text.split(maxsplit=1)
            handler = self.commands.get(command[1:])
            if handler is not None:
                return handler, args[0] if args else ""
        return None
