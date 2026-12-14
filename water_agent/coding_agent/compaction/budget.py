from dataclasses import dataclass, replace

from water_agent.ai.models import ModelSpec
from water_agent.ai.options import ModelOptions

from .estimate import ContextUsageEstimate, estimate_context_tokens
from .recovery import is_context_overflow


@dataclass(frozen=True)
class ContextBudget:
    context_window: int
    reserve_tokens: int = 0
    auto_compact: bool = True
    keep_recent_tokens: int | None = None

    def __post_init__(self) -> None:
        if type(self.context_window) is not int or type(self.reserve_tokens) is not int:
            raise ValueError("上下文窗口和预留量必须为整数")
        if not 0 <= self.reserve_tokens < self.context_window:
            raise ValueError("预留量必须非负且小于上下文窗口")
        if self.keep_recent_tokens is not None and (
            type(self.keep_recent_tokens) is not int or self.keep_recent_tokens <= 0
        ):
            raise ValueError("保留的 token 数必须为正整数")

    @property
    def auto_keep_tokens(self) -> int:
        if self.keep_recent_tokens is not None:
            return self.keep_recent_tokens
        return min(20_000, max(1, self.available // 4))

    @property
    def available(self) -> int:
        return self.context_window - self.reserve_tokens

    def exceeded(self, tokens: int) -> bool:
        if type(tokens) is not int or tokens < 0:
            raise ValueError("上下文用量必须为非负整数")
        return tokens > self.available


    def needs_compaction(
        self, history: list[dict], tools: list[dict] | None, model: ModelSpec | None,
        completed_count: int, *, can_compact: bool,
    ) -> bool:
        """只有允许重建上下文时才返回 True，否则在超限时携带可保存的前缀退出。"""
        estimate = estimate_context_tokens(history, tool_definitions=tools, model=model)
        if not self.exceeded(estimate.tokens):
            return False
        if can_compact:
            return True
        raise ContextBudgetExceeded(estimate, self, history[:completed_count] if completed_count else None)

    def is_overflow(self, reply: dict) -> bool:
        return is_context_overflow(reply)


def resolve_context_budget(
    model: ModelSpec | None, options: ModelOptions, configured: ContextBudget | None, *, auto_compact: bool = True,
) -> ContextBudget | None:
    """模型最大输出能力仅作上限，显式请求的输出长度才占用输入预算。"""
    window = model.context_window if model else None
    if configured is None:
        if window is None:
            return None
        configured = ContextBudget(window, auto_compact=auto_compact)
    return replace(configured, context_window=min(configured.context_window, window or configured.context_window),
                   reserve_tokens=max(configured.reserve_tokens, options.max_output_tokens or 0))


class ContextBudgetExceeded(ValueError):
    """下一次请求未发送，已完成的步骤可由会话层保存。"""

    def __init__(
        self, estimate: ContextUsageEstimate, budget: ContextBudget, completed_history: list[dict] | None,
    ):
        self.estimate = estimate
        self.budget = budget
        self.completed_history = completed_history
        super().__init__(
            f"上下文估算为 {estimate.tokens} tokens，超过可用预算 {budget.available} tokens，"
            "本次模型请求未发送。请缩短输入、减少历史或检查窗口设置。"
        )


def should_compact(
    context_tokens: int,
    context_window: int,
    *,
    reserve_tokens: int,
    enabled: bool = True,
) -> bool:
    """超过可用预算才触发。预算由调用方根据模型配置传入。"""
    exceeded = ContextBudget(context_window, reserve_tokens).exceeded(context_tokens)
    return enabled and exceeded
