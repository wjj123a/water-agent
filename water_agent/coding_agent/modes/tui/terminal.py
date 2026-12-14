"""可滚动的终端对话，输入与进度共用一个 prompt_toolkit 重绘循环。"""

import asyncio
import shutil
import time
from collections.abc import Callable

from prompt_toolkit import PromptSession
from prompt_toolkit.application import get_app
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.input import Input
from prompt_toolkit.output import ColorDepth, Output
from prompt_toolkit.styles import Style

from water_agent.coding_agent.compaction import estimate_context_tokens
from water_agent.coding_agent.modes.presentation import clean
from water_agent.coding_agent.modes.streaming import write_stdout_line
from water_agent.coding_agent.modes.tui.editor import CommandCompleter, bindings
from water_agent.coding_agent.modes.tui.render import Renderer, fit
from water_agent.coding_agent.resources.themes import Theme
from water_agent.coding_agent.session.session import AgentSession


class TerminalUI:
    def __init__(self, session: AgentSession, *, color: bool, write: Callable[[str], None] = write_stdout_line,
                 width: Callable[[], int] = lambda: shutil.get_terminal_size().columns,
                 input: Input | None = None, output: Output | None = None):
        self.session = session
        self.renderer = Renderer(write, width, color)
        self.completer = CommandCompleter(session)
        self.draft = ""
        self.busy = False
        self._timer: asyncio.TimerHandle | None = None
        self.chunks: list[str] = []
        self.preview = ""
        self.progress: dict[str, str] = {}
        self.completed: set[str] = set()
        self.last_batch: list[tuple[dict, dict]] = []
        self.context = ""
        self.terminal = PromptSession[str](
            input=input, output=output, multiline=True, completer=self.completer, complete_while_typing=False,
            color_depth=None if color else ColorDepth.DEPTH_1_BIT,
            key_bindings=bindings(self.set_draft, lambda: self.session.get_last_assistant_text()),
            bottom_toolbar=self._status, reserve_space_for_menu=4,
            prompt_continuation=lambda width, line, soft: "  " if soft else "· ",
        )

    def configure(self, session: AgentSession, theme: Theme, themes: list[str]) -> None:
        if self.session is not session:
            self.last_batch.clear()
        self.session = self.completer.session = session
        self.renderer.theme = theme
        self.completer.themes = themes
        self.terminal.style = Style.from_dict({
            "prompt": theme.colors.get("user", "") if self.renderer.color else "",
            "bottom-toolbar": "noreverse " + (theme.colors.get("notice", "") if self.renderer.color else ""),
        })

    def header(self) -> None:
        self.renderer.line(f"Water Agent  ·  {self.session.cwd}", "assistant")
        self.renderer.line("Tab 补全   Alt+Enter 换行   F2 模型   F3 会话   F5 重载   /help")

    def set_draft(self, text: str) -> None:
        self.draft = text

    def _measure(self) -> None:
        session = self.session
        estimate = estimate_context_tokens(session.messages, model=session.model_spec,
                                           tool_definitions=session.tool_definitions)
        budget = session.context_budget
        self.context = f"上下文 ≈{estimate.tokens}" + (f"/{budget.context_window}" if budget else "")

    def _status(self) -> str:
        session = self.session
        spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.monotonic() * 8) % 10] if self.busy else "·"
        title = f"{spinner} {session.model_name or 'Agent'}  {session.session_name or ''}"
        return fit(f"{title}  {self.context}  累计 {session.usage_stats.total_tokens} tokens", self.renderer.width())

    def _tick(self) -> None:
        self.terminal.app.invalidate()
        self._timer = asyncio.get_running_loop().call_later(0.12, self._tick)

    def _preview(self) -> str:
        width = self.renderer.width()
        if self.progress:
            return fit("  ".join(self.progress.values()), width)
        if not self.preview:
            return ""
        # 预览保留末尾，完成时才将带格式的全文写入回滚区。
        return "\n".join(fit(line, width) for line in self.preview[-max(1, width // 2):].splitlines()[-3:])

    def footer(self) -> str:
        return "\n".join(filter(None, (self._preview(), self._status())))

    async def read_line(self, prompt: str) -> str:
        self._measure()
        selecting = prompt != "你："
        default = "" if selecting else self.draft
        if not selecting:
            self.draft = ""

        def message() -> FormattedText:
            preview = "" if get_app().is_done else self._preview()
            return FormattedText([("", preview + "\n" if preview else ""), ("class:prompt", clean(prompt))])

        return await self.terminal.prompt_async(message, default=default)

    def handle(self, event: dict) -> None:
        kind = event["type"]
        if kind == "agent_start":
            self.busy = True
            if self._timer is None:
                self._tick()
        elif kind == "agent_end":
            self.busy = False
            if self._timer:
                self._timer.cancel()
                self._timer = None
            self.progress.clear()
            self.completed.clear()
            self._measure()
        elif kind == "text_delta":
            delta = event["delta"]
            self.chunks.append(delta)
            self.preview = (self.preview + delta)[-2048:]
        elif kind == "message_end":
            text = "".join(self.chunks) or event.get("text", "")
            self.preview = ""
            self.chunks.clear()
            if text:
                self.renderer.answer(text)
        elif kind.startswith("tool_execution_"):
            key, name = event["tool_call_id"], event["tool_name"]
            if kind == "tool_execution_start":
                self.progress[key] = name
            elif kind == "tool_execution_update":
                self.progress[key] = name + " " + "".join(b["text"] for b in event["partial_result"])[-160:]
            elif kind == "tool_execution_end":
                self.progress.pop(key, None)
                if event.get("cancelled"):
                    self.renderer.line(f"[取消] {name}")
                else:
                    self.completed.add(key)
        elif kind == "turn_end" and self.completed:
            self._batch()
        self.terminal.app.invalidate()

    def _batch(self) -> None:
        results = []
        arguments = {}
        for message in reversed(self.session.messages):
            if message["role"] == "assistant":
                arguments = {b["id"]: b["arguments"] for b in message["content"] if b["type"] == "tool_call"}
                break
            if message["role"] == "tool_result" and message["tool_call_id"] in self.completed:
                results.append(message)
        self.completed.clear()
        self.last_batch = [(row, arguments.get(row["tool_call_id"], {})) for row in reversed(results)]
        for row, args in self.last_batch:
            self.renderer.tool(row, args, expanded=False)

    def expand(self) -> None:
        if not self.last_batch:
            self.renderer.line("暂无工具结果。")
        for row, args in self.last_batch:
            self.renderer.tool(row, args, expanded=True)
