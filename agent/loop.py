import copy


async def run_agent(messages, model, tools):
    history = copy.deepcopy(messages)

    while True:
        reply = await model(history)
        history.append(reply)
        calls = [block for block in reply["content"] if block["type"] == "tool_call"]
        if not calls:
            return history
        for call in calls:
            name = call["name"]
            tool = tools.get(name)
            if tool is None:
                content = [{"type": "text", "text": f"工具{name}未注册"}]
                is_error = True
            else:
                content = await tool(**call["arguments"])
                is_error = False
            history.append({
                "role": "tool_result",
                "tool_call_id": call["id"],
                "tool_name": name,
                "content": content,
                "is_error": is_error
            })
