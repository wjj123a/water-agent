"""一次任务、模型轮次和助手消息的事件边界。"""

import asyncio
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal


def notify_observer(emit: Callable[[dict], None], event: dict) -> None:
    """观察者异常不能改变执行结果。诊断仅含事件名和异常类型。"""
    kind = event["type"]
    try:
        emit(event)
    except Exception as error:
        print(f"监听 {kind} 失败（{type(error).__name__}）", file=sys.stderr)


@contextmanager
def event_scope(
    emit: Callable[[dict], None] | None, kind: Literal["agent", "turn", "message"], **fields: int,
) -> Iterator[dict]:
    """进入时发布开始事件，调用方补充结束字段，退出时由这里统一发送。"""
    end = {"type": f"{kind}_end", **fields}
    try:
        if emit is not None:
            emit({"type": f"{kind}_start", **fields})
        yield end
    except BaseException as error:
        end["stop_reason"] = "aborted" if isinstance(error, asyncio.CancelledError) else "error"
        if kind == "agent":
            end.update(ok=False, text="")
        raise
    finally:
        if emit is not None:
            emit(end)
