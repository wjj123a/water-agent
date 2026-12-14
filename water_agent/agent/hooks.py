"""运行循环所需的工具钩子和上下文策略，由调用方实现。"""

from collections.abc import Callable
from typing import Protocol

from water_agent.ai.models import ModelSpec


class ToolHooks(Protocol):
    validators: dict[str, Callable[[object], dict]]
    sequential_tools: set[str]

    def check_call(self, identity: dict, arguments: dict) -> None: ...

    def process_result(self, identity: dict, content: list[dict], is_error: bool) -> list[dict]: ...


class ContextPolicy(Protocol):
    @property
    def auto_compact(self) -> bool: ...

    def needs_compaction(
        self,
        history: list[dict],
        tools: list[dict] | None,
        model: ModelSpec | None,
        completed_count: int,
        *,
        can_compact: bool,
    ) -> bool: ...

    def is_overflow(self, reply: dict) -> bool: ...
