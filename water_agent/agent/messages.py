"""工具配对、消息回放及中断处理。"""

from collections.abc import Iterable, Iterator

from water_agent.ai.messages import validate_message


def validate_text_result(result: object) -> list[dict]:
    """当前工具和扩展钩子只返回文本块。丢弃未声明的扩展数据。"""
    if not isinstance(result, list) or not all(
        isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        for block in result
    ):
        raise ValueError("工具必须返回文本块列表")
    return [{"type": "text", "text": block["text"]} for block in result]


def interrupted_tool_result(call: dict, *, skipped: bool = False) -> dict:
    """只有确认未启动的工具才能标为跳过。中断时可能已经产生副作用。"""
    text = (
        "任务已取消，此调用已跳过，工具未执行。" if skipped
        else "上次会话中断，工具执行结果未知。请先核实实际状态，不要自动重试。"
    )
    return {
        "role": "tool_result",
        "tool_call_id": call["id"],
        "tool_name": call["name"],
        "content": [{"type": "text", "text": text}],
        "is_error": True,
        "is_synthetic": True,
        "status": "skipped" if skipped else "unknown",
    }


def is_failed_reply(message: dict) -> bool:
    """失败和中止的助手回复只用于当次报告和诊断。"""
    return message["role"] == "assistant" and message.get("stop_reason") in ("error", "aborted")


def iter_replay(messages: Iterable[dict]) -> Iterator[tuple[int, dict]]:
    """保留原始下标，供工具配对定位错误、压缩定位原节点。"""
    skipped: set[str] = set()
    for index, message in enumerate(messages):
        try:
            validate_message(message)
        except ValueError as error:
            raise ValueError(f"第 {index + 1} 条消息的{error}") from error
        if is_failed_reply(message):
            skipped = {
                block["id"] for block in message["content"]
                if block["type"] == "tool_call" and isinstance(block.get("id"), str)
            }
            continue
        if message["role"] != "tool_result":
            skipped.clear()
        elif skipped and message.get("is_synthetic") is True:
            # 旧版恢复逻辑可能为未执行的失败调用生成过占位结果。
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str) and call_id in skipped:
                skipped.remove(call_id)
                continue
        yield index, message


def _check_pairs(rows: Iterable[tuple[int, dict]], *, allow_incomplete: bool = False) -> list[dict]:
    """使用原始消息位置报告错误。仅恢复会话时允许尾部缺少结果。"""
    pending: dict[str, dict] = {}
    for offset, message in rows:
        index = offset + 1
        if message["role"] == "tool_result":
            call_id = message["tool_call_id"]
            if call_id not in pending:
                raise ValueError(f"第 {index} 条消息的工具结果没有对应的请求")
            if message["tool_name"] != pending[call_id]["name"]:
                raise ValueError(f"第 {index} 条消息的 tool_name 与工具调用不符")
            del pending[call_id]
            continue
        if pending:
            raise ValueError(f"第 {index} 条消息之前的工具调用缺少结果")
        if message["role"] == "assistant":
            for block in message["content"]:
                if block["type"] == "tool_call":
                    pending[block["id"]] = block
    if pending and not allow_incomplete:
        raise ValueError("历史末尾的工具调用缺少结果")
    return list(pending.values())


def pending_tool_calls(messages: Iterable[dict]) -> list[dict]:
    """按调用顺序返回末尾待配对的工具块。"""
    return _check_pairs(iter_replay(messages), allow_incomplete=True)


def check_tool_pairs(messages: list[dict]) -> None:
    """分支、复制和压缩的切点必须落在完整批次之外。"""
    _check_pairs(iter_replay(messages))


def replay_history(messages: Iterable[dict]) -> list[dict]:
    """在发给模型之前校验完整历史，复用同一次过滤和字段检查的结果。"""
    rows = list(iter_replay(messages))
    _check_pairs(rows)
    return [message for _, message in rows]
