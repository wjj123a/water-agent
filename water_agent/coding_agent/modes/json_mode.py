"""一次任务的 UTF-8 JSONL 事件流。标准输出仅包含事件。"""

import asyncio
import json
import sys
from collections.abc import Callable

from water_agent.agent.result import AgentResult
from water_agent.coding_agent.modes.print_mode import SubmitPrompt, write_stderr


def write_json_stdout(line: str) -> None:
    # Windows 重定向时也使用 UTF-8 和单一 LF。StringIO 等文本流没有 buffer。
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:
        sys.stdout.write(line)
        sys.stdout.flush()
    else:
        buffer.write(line.encode("utf-8"))
        buffer.flush()


class JsonEventWriter:
    def __init__(self, write: Callable[[str], None] = write_json_stdout):
        self.write = write

    def __call__(self, event: dict) -> None:
        line = json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        # 兼容额外把 Unicode 分隔符视作换行的逐行读取器。
        line = line.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029").replace("\x85", "\\u0085")
        self.write(line + "\n")


async def run_json_mode(
    submit: SubmitPrompt,
    *,
    session_header: dict,
    write: Callable[[str], None] = write_json_stdout,
    write_error: Callable[[str], None] = write_stderr,
) -> int:
    """把事件实时交给调用方，结束时只附带本次最终回答和可用的用量。"""
    emit = JsonEventWriter(write)
    emit(session_header)
    end = await run_json_task(submit, emit=emit, write_error=write_error)
    return 0 if end["ok"] else 1


async def run_json_task(
    submit: SubmitPrompt, *, emit: Callable[[dict], None], write_error: Callable[[str], None],
) -> dict:
    """JSON 和 RPC 共用的任务生命周期。会话头由单次 JSON 模式输出。"""
    def forward(event: dict) -> None:
        # 协议边界还要涵盖会话创建、关闭和自定义 submit。
        if event["type"] not in ("agent_start", "agent_end"):
            emit(event)

    emit({"type": "agent_start"})
    try:
        history = await submit(on_event=forward)
    except asyncio.CancelledError:
        emit({"type": "agent_end", "ok": False, "stop_reason": "aborted", "text": ""})
        raise
    except Exception as error:
        # 单个模型或适配器异常只结束本轮，RPC 仍需接收后续命令。
        failure = {"type": "agent_end", "ok": False, "stop_reason": "error", "text": ""}
        emit(failure)
        write_error(f"{error}\n")
        return failure

    result = AgentResult.from_history(history)
    end = result.end_event()
    emit(end)
    if result.error is not None:
        write_error(result.error + "\n")
    return end
