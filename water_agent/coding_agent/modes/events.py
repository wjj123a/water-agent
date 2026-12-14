from collections.abc import Callable, Mapping


class EventDispatcher:
    """根据事件类型分发给当前运行模式注册的处理器。"""

    def __init__(self, handlers: Mapping[str, Callable[[dict], None]]):
        self.handlers = dict(handlers)

    def __call__(self, event: dict) -> None:
        handler = self.handlers.get(event["type"])
        if handler is not None:
            handler(event)
