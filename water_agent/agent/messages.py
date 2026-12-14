"""会话历史和压缩准备共用的内部消息校验。"""

from collections.abc import Iterable


def pending_tool_calls(messages: Iterable[dict]) -> list[dict]:
    """只允许最后一批缺结果。按调用顺序返回待配对的工具块。"""
    pending: dict[str, dict] = {}
    for index, message in enumerate(messages, start=1):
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
