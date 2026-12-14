"""跨工具的多模态回执与排队取消信号。"""

import asyncio
from dataclasses import dataclass


class ToolSkipped(asyncio.CancelledError):
    """在取得执行权前取消，工具尚未产生副作用。"""


@dataclass(frozen=True)
class ToolImage:
    description: str
    block: dict[str, str]
