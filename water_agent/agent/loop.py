import asyncio
import copy
from collections.abc import Callable

from water_agent.tools.validation import validate_tool_arguments


async def execute_tool_call(
    call: dict,
    tools: dict,
    definitions_by_name: dict,
    *,
    on_event: Callable[[dict], None] | None = None,
    truncated: bool = False,
) -> dict:
    name = call["name"]
    identity = {"tool_call_id": call["id"], "tool_name": name}
    if on_event is not None:
        on_event({"type": "tool_execution_start", **identity})

    is_error = True
    tool = tools.get(name)
    if truncated:
        content = [{"type": "text", "text": "模型输出被截断，请重新生成完整的工具参数。"}]
    elif tool is None:
        content = [{"type": "text", "text": f"工具{name}未注册"}]
    else:
        try:
            arguments = call["arguments"]
            definition = definitions_by_name.get(name)
            if definition is not None:
                arguments = validate_tool_arguments(definition, arguments)

            content = await tool(**arguments)
            is_error = False
        except asyncio.CancelledError:
            if on_event is not None:
                on_event({"type": "tool_execution_end", **identity, "is_error": True, "cancelled": True})
            raise
        except Exception as error:
            content = [{"type": "text", "text": f"发生错误{error}"}]

    if on_event is not None:
        on_event({"type": "tool_execution_end", **identity, "is_error": is_error})
    return {"role": "tool_result", **identity, "content": content, "is_error": is_error}


async def _request_reply(
    model, history, on_event: Callable[[dict], None] | None, *, stream_text: bool,
):
    if on_event is None:
        return await model(history)

    def emit_text(delta: str) -> None:
        on_event({"type": "text_delta", "delta": delta})

    end_event = {"type": "message_end"}
    try:
        if stream_text:
            return await model(history, on_text_delta=emit_text)

        reply = await model(history)
        if reply.get("stop_reason") not in ("error", "aborted"):
            blocks = reply["content"]
            if not any(block["type"] == "tool_call" for block in blocks):
                end_event["text"] = "".join(block["text"] for block in blocks if block["type"] == "text")
        return reply
    finally:
        on_event(end_event)


async def run_agent(
    messages, model, tools, *, tool_execution="sequential", tool_definitions=None,
    on_event: Callable[[dict], None] | None = None,
    stream_text: bool = True,
    get_steering_message: Callable[[], dict | None] | None = None,
    get_follow_up_message: Callable[[], dict | None] | None = None,
):
    history = copy.deepcopy(messages)
    definitions_by_name = {
        definition["name"]: definition
        for definition in (tool_definitions or [])
    }
    pending = get_steering_message() if get_steering_message is not None else None
    while True:
        if pending is not None:
            history.append(pending)

        reply = await _request_reply(model, history, on_event, stream_text=stream_text)
        history.append(reply)
        if reply.get("stop_reason") in ("error", "aborted"):
            return history
        calls = [block for block in reply["content"] if block["type"] == "tool_call"]
        if calls:
            truncated = reply.get("stop_reason") == "length"

            async def execute(call):
                return await execute_tool_call(
                    call, tools, definitions_by_name, on_event=on_event, truncated=truncated,
                )

            if truncated or tool_execution == "sequential":
                results = [await execute(call) for call in calls]
            elif tool_execution == "parallel":
                results = await asyncio.gather(*(execute(call) for call in calls))
            else:
                raise ValueError(f"未知的工具执行方式：{tool_execution}")
            history.extend(results)

        # 先回填整批工具结果，再取一条引导消息。
        pending = get_steering_message() if get_steering_message is not None else None
        if calls or pending is not None:
            continue

        # 只有原本可以结束运行时，才轮到后续任务。
        pending = get_follow_up_message() if get_follow_up_message is not None else None
        if pending is None:
            return history
