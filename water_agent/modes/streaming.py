from collections.abc import Callable


def write_stdout(text: str) -> None:
    print(text, end="", flush=True)


def write_stdout_line(text: str) -> None:
    print(text, flush=True)


class ToolStatusPrinter:
    """显示工具名和执行状态，参数和结果正文保留在会话中。"""

    def __init__(self, write_line: Callable[[str], None]):
        self.write_line = write_line

    def __call__(self, event: dict) -> None:
        if event["type"] == "tool_execution_start":
            status = "执行中"
        elif event["type"] == "tool_execution_update":
            text = "".join(block["text"] for block in event["partial_result"])
            line = f"[进度] {event['tool_name']} ({event['tool_call_id']}) {text}"
            self.write_line("".join(c if c.isprintable() else " " for c in line))
            return
        elif event["type"] == "tool_execution_end":
            if event.get("cancelled"):
                status = "已取消"
            else:
                status = "失败" if event["is_error"] else "已完成"
        else:
            return
        self.write_line(f"[{status}] {event['tool_name']}")


class TextStreamPrinter:
    """按助手消息输出文本。只有工具调用的消息不占一行。"""

    def __init__(self, write: Callable[[str], None], *, prefix: str = ""):
        self.write = write
        self.prefix = prefix
        self.started = False
        self.ends_with_newline = False

    def __call__(self, event: dict) -> None:
        if event["type"] == "text_delta":
            delta = event["delta"]
            self.write(delta if self.started else self.prefix + delta)
            self.started = True
            self.ends_with_newline = delta.endswith("\n")
        elif event["type"] == "message_end":
            self.finish_line()

    def finish_line(self) -> None:
        """在消息结束或插入交互提示时收尾，避免提示与正文连在一起。"""
        if self.started and not self.ends_with_newline:
            self.write("\n")
        self.started = False
