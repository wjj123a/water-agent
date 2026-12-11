import asyncio
import copy


async def execute_tool_call(call, tools):
    name = call["name"]
    tool = tools.get(name)
    if tool is None:
        content = [{"type": "text", "text": f"工具{name}未注册"}]
        is_error = True
    else:
        try:
            content = await tool(**call["arguments"])
            is_error = False
        except Exception as e:
            is_error = True
            content = [{"type": "text", "text": f"发生错误{e}"}]
    return {
        "role": "tool_result",
        "tool_call_id": call["id"],
        "tool_name": name,
        "content": content,
        "is_error": is_error
    }


async def run_agent(messages, model, tools, *, tool_execution="sequential"):
    history = copy.deepcopy(messages)

    while True:
        reply = await model(history)
        history.append(reply)
        if reply.get("stop_reason") in ("error", "aborted"):
            return history
        calls = [block for block in reply["content"] if block["type"] == "tool_call"]
        if not calls:
            return history
        results = []
        if reply.get("stop_reason") == "length":
            for call in calls:
                results.append({
                    "role": "tool_result",
                    "tool_call_id": call["id"],
                    "tool_name": call["name"],
                    "content": [{"type": "text", "text": "模型输出被截断，请重新生成完整的工具参数。"}],
                    "is_error": True,
                })
        elif tool_execution == "sequential":
            results = []
            for call in calls:
                result = await execute_tool_call(call, tools)
                results.append(result)
        elif tool_execution == "parallel":
            pending = [execute_tool_call(call, tools) for call in calls]
            results = await asyncio.gather(*pending)
        else:
            raise ValueError(f"未知的工具执行方式：{tool_execution}")
        history.extend(results)
