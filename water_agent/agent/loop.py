import asyncio
import copy

from water_agent.tools.validation import validate_tool_arguments


async def execute_tool_call(call, tools, definitions_by_name):
    name = call["name"]
    tool = tools.get(name)
    if tool is None:
        content = [{"type": "text", "text": f"工具{name}未注册"}]
        is_error = True
    else:

        try:
            arguments = call["arguments"]
            definition = definitions_by_name.get(name)
            if definition is not None:
                arguments = validate_tool_arguments(definition, arguments)

            content = await tool(**arguments)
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


async def run_agent(messages, model, tools, *, tool_execution="sequential", tool_definitions=None):
    history = copy.deepcopy(messages)
    definitions_by_name = {
        definition["name"]: definition
        for definition in (tool_definitions or [])
    }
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
                result = await execute_tool_call(call, tools, definitions_by_name)
                results.append(result)
        elif tool_execution == "parallel":
            pending = [
                execute_tool_call(call, tools, definitions_by_name)
                for call in calls
            ]
            results = await asyncio.gather(*pending)
        else:
            raise ValueError(f"未知的工具执行方式：{tool_execution}")
        history.extend(results)
