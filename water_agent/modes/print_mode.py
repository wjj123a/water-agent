"""单次运行任务，分别输出回答与诊断信息，并返回进程退出码。"""

import sys
from collections.abc import Callable
from typing import Protocol

from water_agent.modes.streaming import TextStreamPrinter, write_stdout


class SubmitPrompt(Protocol):
    async def __call__(self, *, on_event: Callable[[dict], None] | None) -> list[dict]: ...


def write_stderr(text: str) -> None:
    print(text, file=sys.stderr, end="", flush=True)


async def run_print_mode(
    submit: SubmitPrompt,
    *,
    stream: bool = False,
    write: Callable[[str], None] = write_stdout,
    write_error: Callable[[str], None] = write_stderr,
) -> int:
    """只提交一次。流式已经写出的内容不再从历史中重复打印。"""
    printer = TextStreamPrinter(write) if stream else None
    try:
        history = await submit(on_event=printer)
    except (RuntimeError, ValueError, OSError) as error:
        if printer is not None:
            printer.finish_line()
        write_error(f"{error}\n")
        return 1

    if printer is not None:
        printer.finish_line()
    if not history or history[-1].get("role") != "assistant":
        write_error("未收到最终助手回复。\n")
        return 1

    reply = history[-1]
    reason = reply.get("stop_reason")
    if reason in ("error", "aborted"):
        write_error((reply.get("error_message") or "模型请求失败或中止") + "\n")
        return 1
    if reason == "content_filter":
        write_error("模型回复被内容过滤器拦截。\n")
        return 1

    if not stream:
        text = "".join(block["text"] for block in reply["content"] if block["type"] == "text")
        if text:
            write(text if text.endswith("\n") else text + "\n")
    if reason == "length":
        write_error("模型达到输出长度限制，回复已截断。\n")
        return 1
    return 0
