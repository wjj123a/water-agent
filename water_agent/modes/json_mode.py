"""一次任务的 UTF-8 JSONL 事件流。标准输出仅包含事件。"""

import asyncio
import json
import sys
from collections.abc import Callable

from water_agent.modes.print_mode import SubmitPrompt, final_reply_error, reply_text, write_stderr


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
    emit({"type": "agent_start"})
    try:
        history = await submit(on_event=emit)
    except asyncio.CancelledError:
        emit({"type": "agent_end", "ok": False, "stop_reason": "aborted", "text": ""})
        raise
    except (RuntimeError, ValueError, OSError) as error:
        emit({"type": "agent_end", "ok": False, "stop_reason": "error", "text": ""})
        write_error(f"{error}\n")
        return 1

    diagnostic = final_reply_error(history)
    reply = history[-1] if history and history[-1].get("role") == "assistant" else None
    end = {
        "type": "agent_end",
        "ok": diagnostic is None,
        "stop_reason": (reply.get("stop_reason") or "stop") if reply else "error",
        "text": reply_text(reply) if reply else "",
    }
    if reply and reply.get("usage") is not None:
        end["usage"] = reply["usage"]
    emit(end)
    if diagnostic is not None:
        write_error(diagnostic + "\n")
        return 1
    return 0
