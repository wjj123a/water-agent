"""每次运行独立消费的两类待处理消息。"""

from collections import deque


class MessageQueue:
    def __init__(self) -> None:
        self._steering: deque[dict] = deque()
        self._follow_ups: deque[dict] = deque()

    def steer(self, message: dict) -> None:
        self._steering.append(message)

    def follow_up(self, message: dict) -> None:
        self._follow_ups.append(message)

    def take_steering(self) -> dict | None:
        return self._steering.popleft() if self._steering else None

    def take_follow_up(self) -> dict | None:
        return self._follow_ups.popleft() if self._follow_ups else None

    def clear(self) -> None:
        self._steering.clear()
        self._follow_ups.clear()

    def drain(self) -> dict[str, list[str]]:
        def texts(queue: deque[dict]) -> list[str]:
            return ["".join(b["text"] for b in m["content"] if b["type"] == "text") for m in queue]

        pending = {"steering": texts(self._steering), "followUp": texts(self._follow_ups)}
        self.clear()
        return pending
