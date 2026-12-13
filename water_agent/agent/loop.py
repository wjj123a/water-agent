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

    try:
        if not stream_text:
            return await model(history)
        return await model(history, on_text_delta=emit_text)
    finally:
        on_event({"type": "message_end"})


async def run_agent(
    messages, model, tools, *, tool_execution="sequential", tool_definitions=None,
    on_event: Callable[[dict], None] | None = None,
    stream_text: bool = True,
):
    history = copy.deepcopy(messages)
    definitions_by_name = {
        definition["name"]: definition
        for definition in (tool_definitions or [])
    }
    while True:
        reply = await _request_reply(model, history, on_event, stream_text=stream_text)
        history.append(reply)
        if reply.get("stop_reason") in ("error", "aborted"):
            return history
        calls = [block for block in reply["content"] if block["type"] == "tool_call"]
        if not calls:
            return history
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
