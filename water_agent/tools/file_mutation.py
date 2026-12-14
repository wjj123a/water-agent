"""同一事件循环内，所有内置写文件工具共享按目标路径分配的锁。"""

import asyncio
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from weakref import WeakValueDictionary


# 持有者和等待者保留强引用。最后一次使用结束后无需永久保留路径。
_locks: WeakValueDictionary[tuple[asyncio.AbstractEventLoop, Path], asyncio.Lock] = WeakValueDictionary()


class MutationSkipped(asyncio.CancelledError):
    """等待路径锁时被取消，尚未提交文件修改。"""


async def mutate_file(target: Path, mutation: Callable[[Path], None]) -> None:
    """按进入顺序执行一次完整的文件修改，等待锁期间可以直接取消。"""
    # 第一次 await 前登记，避免异步路径查询乱序。WindowsPath 比较时忽略大小写。
    key = (asyncio.get_running_loop(), target.resolve())
    lock = _locks.setdefault(key, asyncio.Lock())
    try:
        await lock.acquire()
    except asyncio.CancelledError as error:
        raise MutationSkipped(*error.args) from error
    try:
        # 取消等待者不会停止已经运行的线程。必须等它完成才能释放路径锁。
        worker = asyncio.gather(asyncio.to_thread(mutation, target), return_exceptions=True)
        try:
            result, = await asyncio.shield(worker)
        except asyncio.CancelledError:
            while not worker.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(worker)
            raise
        if isinstance(result, BaseException):
            raise result
    finally:
        lock.release()
