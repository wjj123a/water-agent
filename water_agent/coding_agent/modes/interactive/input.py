"""异步输入和无回显登录。"""

import asyncio
import inspect
import os
import stat
import sys
from collections.abc import Awaitable, Callable

Reader = Callable[[str], str | Awaitable[str]]


async def _read_secret(prompt: str) -> str:
    if not sys.stdin.isatty():
        raise RuntimeError("请输入交互终端进行登录，不能从管道读取密钥")
    from prompt_toolkit import PromptSession

    # 独立的密码输入会话，不复用普通命令的历史记录。
    return await PromptSession[str]().prompt_async(prompt, is_password=True)


def _is_input_file() -> bool:
    # Windows 管道也可能报告 seekable() 为 True，优先使用文件描述符的类型。
    try:
        return stat.S_ISREG(os.fstat(sys.stdin.fileno()).st_mode)
    except (OSError, AttributeError):
        return sys.stdin.seekable()


async def _read_input(read_line: Reader, prompt: str = "你：") -> str:
    try:
        if inspect.iscoroutinefunction(read_line):
            return await read_line(prompt)
        value = await asyncio.to_thread(read_line, prompt)
        return await value if inspect.isawaitable(value) else value
    except KeyboardInterrupt:
        return "/cancel"
