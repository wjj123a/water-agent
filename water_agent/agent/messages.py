"""会话历史和压缩准备共用的内部消息校验。"""


def check_tool_pairs(messages: list[dict]) -> None:
    """历史中的每组工具请求必须在下一条普通消息前收到全部结果。"""
    pending: set[str] = set()
    for message in messages:
        if message["role"] == "tool_result":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending:
                raise ValueError("工具结果没有对应的请求")
            pending.remove(call_id)
            continue
        if pending:
            raise ValueError("历史中的工具调用缺少结果")
        if message["role"] == "assistant":
            for block in message["content"]:
                if block["type"] == "tool_call":
                    call_id = block.get("id")
                    if not isinstance(call_id, str) or not call_id or call_id in pending:
                        raise ValueError("工具调用 ID 无效或重复")
                    pending.add(call_id)
    if pending:
        raise ValueError("历史末尾的工具调用缺少结果")
