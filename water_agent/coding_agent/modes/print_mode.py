"""单次运行任务，分别输出回答与诊断信息，并返回进程退出码。"""

import sys
from collections.abc import Callable
from typing import Protocol

from water_agent.agent.result import AgentResult
from water_agent.coding_agent.modes.streaming import TextStreamPrinter, write_stdout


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
    result = AgentResult.from_history(history)
    if not stream and result.text and (result.ok or result.stop_reason == "length"):
        write(result.text if result.text.endswith("\n") else result.text + "\n")
    if result.error is not None:
        write_error(result.error + "\n")
        return 1
    return 0
