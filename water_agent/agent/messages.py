"""会话历史和压缩准备共用的内部消息校验。"""

from collections.abc import Iterable, Iterator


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


def pending_tool_calls(messages: Iterable[dict]) -> list[dict]:
    """只允许最后一批缺结果。按调用顺序返回待配对的工具块。"""
    pending: dict[str, dict] = {}
    for offset, message in iter_replay(messages):
        index = offset + 1
        if message["role"] == "tool_result":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending:
                raise ValueError(f"第 {index} 条消息的工具结果没有对应的请求")
            del pending[call_id]
            continue
        if pending:
            raise ValueError(f"第 {index} 条消息之前的工具调用缺少结果")
        if message["role"] == "assistant":
            for block in message["content"]:
                if block["type"] == "tool_call":
                    call_id = block.get("id")
                    if not isinstance(call_id, str) or not call_id or call_id in pending:
                        raise ValueError(f"第 {index} 条消息的工具调用 ID 无效或重复")
                    pending[call_id] = block
    return list(pending.values())


def check_tool_pairs(messages: list[dict]) -> None:
    """分支、复制和压缩的切点必须落在完整批次之外。"""
    if pending_tool_calls(messages):
        raise ValueError("历史末尾的工具调用缺少结果")
