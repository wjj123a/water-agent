"""终端回滚区只接收已完成的回答和工具结果。"""

from collections.abc import Callable
from difflib import unified_diff
from io import StringIO

from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text

from water_agent.themes import SYSTEM, Theme


def clean(text: str) -> str:
    return "".join(c if c.isprintable() or c in "\n\t" else "?" for c in text.replace("\r\n", "\n"))


def fit(value: str, width: int) -> str:
    line = Text(" ".join(clean(value).split()))
    line.truncate(max(width, 1), overflow="ellipsis")
    return line.plain


def edit_diff(arguments: dict) -> str:
    # 仅显示已成功应用的替换块，不重复打开文件或假定文件仍在原位置。
    lines = []
    for edit in arguments.get("edits", []):
        if not isinstance(edit, dict):
            continue
        before, after = edit.get("oldText"), edit.get("newText")
        if not isinstance(before, str) or not isinstance(after, str):
            continue
        if len(before) + len(after) > 32768:
            lines.append("替换片段过长，省略差异。")
            continue
        delta = unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True), lineterm="")
        lines.extend(line.rstrip("\r\n") for line in list(delta)[2:])
    return "\n".join(lines)


class Renderer:
    def __init__(self, write: Callable[[str], None], width: Callable[[], int], color: bool):
        self.write = write
        self.width = width
        self.color = color
        self.theme: Theme = SYSTEM

    def line(self, value: str, role: str = "notice") -> None:
        label = Text(clean(value), style=self.theme.colors.get(role, ""))
        self.render(label)

    def render(self, body: Text | Markdown) -> None:
        output = StringIO()
        console = Console(file=output, width=max(1, self.width()), force_terminal=self.color,
                          color_system="truecolor" if self.color else None, markup=False, highlight=False)
        console.print(body)
        self.write(output.getvalue().rstrip("\n"))

    def answer(self, value: str) -> None:
        self.line("Agent", "assistant")
        text = clean(value)
        if self.width() < 24:
            self.render(Text(text))
            return
        try:
            self.render(Markdown(text, code_theme="friendly" if self.theme.name == "light" else "monokai"))
        except Exception:
            # Markdown 解析或代码高亮失败时仍保留原文。
            self.render(Text(text))

    def tool(self, message: dict, arguments: dict, *, expanded: bool) -> None:
        name = message["tool_name"]
        contents = "\n".join(b["text"] for b in message["content"] if b["type"] == "text")
        diff = name == "edit" and not message.get("is_error")
        if diff:
            contents = edit_diff(arguments) or contents
        title = "失败" if message.get("is_error") else "完成"
        self.line(f"[{title}] {name} {arguments.get('path', '')}".rstrip(),
                  "error" if message.get("is_error") else "tool")
        rows = clean(contents).splitlines()
        visible = 10 if diff else 4
        body = Text()
        collapsed = not expanded and len(rows) > visible
        for row in rows if expanded else rows[:visible]:
            role = "success" if diff and row.startswith("+") else "error" if diff and row.startswith("-") else ""
            line = Text(row, style=self.theme.colors.get(role, ""))
            if not expanded and line.cell_len > self.width():
                collapsed = True
                line.truncate(self.width(), overflow="ellipsis")
            if body:
                body.append("\n")
            body.append_text(line)
        if body:
            self.render(body)
        if collapsed:
            self.line("… /expand 查看完整结果")
