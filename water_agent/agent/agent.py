"""有状态的通用 Agent。历史由调用方传入并接收，运行期间可追加排队输入。"""

from collections.abc import Awaitable, Callable

from .loop import run_agent
from .queue import MessageQueue


class Agent:
    def __init__(self) -> None:
        self.queue = MessageQueue()
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    async def run(
        self,
        messages: list[dict],
        model: Callable[..., Awaitable[dict]],
        tools: dict[str, Callable],
        **options,
    ) -> list[dict]:
        if self._running:
            raise RuntimeError("此 Agent 正在运行，请将输入加入队列")
        self._running = True
        try:
            return await run_agent(
                messages,
                model,
                tools,
                get_steering_message=self.queue.take_steering,
                get_follow_up_message=self.queue.take_follow_up,
                **options,
            )
        finally:
            self.queue.clear()
            self._running = False
