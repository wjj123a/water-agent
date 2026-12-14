from copy import deepcopy
from dataclasses import dataclass

from water_agent.agent.messages import check_tool_pairs
from water_agent.ai.models import ModelSpec

from .estimate import _estimate_tool_tokens, _text_units, estimate_context_tokens, estimate_tokens


@dataclass(frozen=True)
class CutPoint:
    """保留原文的起点，以及切到轮内时对应的用户消息下标。"""

    first_kept_index: int
    turn_start_index: int | None

    @property
    def is_split_turn(self) -> bool:
        return self.turn_start_index is not None


@dataclass(frozen=True)
class CompactionPreparation:
    """一次切分的快照。系统提示和旧摘要独立于待摘要的对话。"""

    cut_point: CutPoint
    system_messages: list[dict]
    messages_to_summarize: list[dict]
    turn_prefix_messages: list[dict]
    kept_messages: list[dict]
    previous_summary: str | None
    tokens_before: int


def _dialogue_start(messages: list[dict]) -> int:
    start = 0
    while start < len(messages) and messages[start]["role"] == "system":
        start += 1
    return start


def find_cut_point(messages: list[dict], *, keep_recent_tokens: int) -> CutPoint | None:
    """在当前分支选择保留原文的起点。系统提示单独保留，不参与切分。"""
    if type(keep_recent_tokens) is not int or keep_recent_tokens <= 0:
        raise ValueError("保留的 token 数必须为正整数")

    start = _dialogue_start(messages)
    total = 0
    candidate = None
    for index in range(len(messages) - 1, start - 1, -1):
        message = messages[index]
        if message["role"] in ("user", "assistant") and not message.get("is_tool_attachment"):
            candidate = index
        total += estimate_tokens(message)
        # 落在工具结果上时，优先从整批结果之后保留。
        # 若结果就在末尾，则继续回退到发起调用的助手消息。
        if total >= keep_recent_tokens and candidate is not None:
            break
    else:
        return None

    if candidate == start:
        return None
    if messages[candidate]["role"] == "user":
        return CutPoint(candidate, None)

    for index in range(candidate - 1, start - 1, -1):
        if messages[index]["role"] == "user" and not messages[index].get("is_tool_attachment"):
            return CutPoint(candidate, index)
    return None


def prepare_compaction(
    messages: list[dict],
    *,
    keep_recent_tokens: int,
    previous_summary: str | None = None,
    tool_definitions: list[dict] | None = None,
    model: ModelSpec | None = None,
) -> CompactionPreparation | None:
    """准备当前分支的压缩数据。再次压缩时，旧摘要单独传入，消息从上次保留处开始。"""
    if previous_summary is not None and (not isinstance(previous_summary, str) or not previous_summary.strip()):
        raise ValueError("已有摘要必须为非空文本")
    check_tool_pairs(messages)
    cut = find_cut_point(messages, keep_recent_tokens=keep_recent_tokens)
    if cut is None:
        return None

    start = _dialogue_start(messages)
    kept = cut.first_kept_index
    # 整轮保留时两个边界重合，本轮前半段自然为空。下标 0 也可能是轮次起点。
    history_end = cut.turn_start_index if cut.turn_start_index is not None else kept

    if previous_summary is None:
        tokens_before = estimate_context_tokens(messages, tool_definitions=tool_definitions, model=model).tokens
    else:
        # 保留消息的 usage 可能来自压缩前的长上下文，按当前可见内容重新估算。
        tokens_before = sum(estimate_tokens(message) for message in messages)
        tokens_before += (_text_units(previous_summary) + 3) // 4
        tokens_before += _estimate_tool_tokens(tool_definitions)

    snapshot = deepcopy(messages)
    return CompactionPreparation(
        cut_point=cut,
        system_messages=snapshot[:start],
        messages_to_summarize=snapshot[start:history_end],
        turn_prefix_messages=snapshot[history_end:kept],
        kept_messages=snapshot[kept:],
        previous_summary=previous_summary,
        tokens_before=tokens_before,
    )
