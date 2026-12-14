"""工具可以主动报告可公开显示的进度，无需改变工具参数定义。"""

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident


_reporter: ContextVar[Callable[[str], None] | None] = ContextVar("tool_progress", default=None)


def report_tool_progress(text: str) -> None:
    """发布一条临时进度。工具仍需通过返回值交付最终结果。"""
    report = _reporter.get()
    if report is not None and text:
        report(text)


@contextmanager
def tool_progress(on_update: Callable[[str], None] | None) -> Iterator[None]:
    """并行调用各自绑定回调。子任务继承的回调也必须在本次工具退出时失效。"""
    loop = asyncio.get_running_loop()
    owner = asyncio.current_task()
    thread = get_ident()

    def deliver(text: str) -> None:
        if on_update is not None and not (owner and owner.cancelling()):
            on_update(text)

    def report(text: str) -> None:
        if on_update is None:
            return
        if get_ident() == thread:
            deliver(text)
        else:
            # asyncio.to_thread 继承上下文，观察者仍在原事件循环中运行。
            loop.call_soon_threadsafe(deliver, text)

    token = _reporter.set(report if on_update is not None else None)
    try:
        yield
    finally:
        on_update = None
        _reporter.reset(token)
