import asyncio
import copy
from collections.abc import Awaitable, Callable

from water_agent.agent.messages import interrupted_tool_result, iter_replay
from water_agent.compaction import ContextBudget, ContextBudgetExceeded, estimate_context_tokens, is_context_overflow
from water_agent.extensions import ExtensionAPI
from water_agent.extensions.api import validate_text_result
from water_agent.tools.validation import validate_tool_arguments


async def execute_tool_call(
    call: dict,
    tools: dict,
    definitions_by_name: dict,
    *,
    on_event: Callable[[dict], None] | None = None,
    truncated: bool = False,
    extensions: ExtensionAPI | None = None,
) -> dict:
    name = call["name"]
    identity = {"tool_call_id": call["id"], "tool_name": name}
    if on_event is not None:
        on_event({"type": "tool_execution_start", **identity})

    is_error = True
    tool = tools.get(name)
    if truncated:
        content = [{"type": "text", "text": "模型输出被截断，请重新生成完整的工具参数。"}]
    elif "arguments_error" in call:
        content = [{"type": "text", "text": call["arguments_error"]}]
    elif tool is None:
        content = [{"type": "text", "text": f"工具{name}未注册"}]
    else:
        try:
            arguments = call["arguments"]
            definition = definitions_by_name.get(name)
            if extensions is not None and name in extensions.validators:
                arguments = extensions.validators[name](arguments)
            elif definition is not None:
                arguments = validate_tool_arguments(definition, arguments)

            if extensions is not None:
                extensions.check_call(identity, arguments)
            content = await tool(**arguments)
            if extensions is not None and name in extensions.tools:
                content = validate_text_result(content)
            is_error = False
        except asyncio.CancelledError:
            if on_event is not None:
                on_event({"type": "tool_execution_end", **identity, "is_error": True, "cancelled": True})
            raise
        except Exception as error:
            content = [{"type": "text", "text": f"发生错误{error}"}]

    if extensions is not None:
        try:
            content = extensions.process_result(identity, content, is_error)
        except Exception as error:
            is_error = True
            content = [{"type": "text", "text": f"扩展处理工具结果失败：{error}"}]
    if on_event is not None:
        on_event({"type": "tool_execution_end", **identity, "is_error": is_error})
    return {"role": "tool_result", **identity, "content": content, "is_error": is_error}


async def _execute_tool_batch(
    calls: list[dict],
    execute: Callable[[dict], Awaitable[dict]],
    commit: Callable[[list[dict]], None],
    *,
    parallel: bool,
) -> None:
    """按原下标收集回执。只有当前批次已有真实结果时，取消才需要补齐其余调用。"""
    started: set[int] = set()
    completed: dict[int, dict] = {}

    async def run_one(index: int) -> None:
        started.add(index)
        completed[index] = await execute(calls[index])

    tasks: list[asyncio.Task[None]] = []
    try:
        if parallel:
            tasks = [asyncio.create_task(run_one(i)) for i in range(len(calls))]
            await asyncio.gather(*tasks)
        else:
            for i in range(len(calls)):
                await run_one(i)
    except asyncio.CancelledError:
        # 单个子任务取消时，gather 不会停止同批工具。外层取消时则可能已有工具在异步清理。
        pending = [task for task in tasks if not task.done()]
        for task in pending:
            if not task.cancelling():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if completed:
            commit([
                completed[i] if i in completed else interrupted_tool_result(call, skipped=i not in started)
                for i, call in enumerate(calls)
            ])
        raise
    commit([completed[i] for i in range(len(calls))])


async def _request_reply(
    model, history, on_event: Callable[[dict], None] | None, *, stream_text: bool,
    recover_overflow: Callable[[], Awaitable[list[dict] | None]] | None = None,
) -> tuple[list[dict], dict]:
    """在同一次回答中最多恢复一次，已展示的流式内容不能重放。"""
    emitted = False

    def emit_text(delta: str) -> None:
        nonlocal emitted
        if on_event is not None:
            emitted = emitted or bool(delta)
            on_event({"type": "text_delta", "delta": delta})

    async def request(messages: list[dict]) -> dict:
        if stream_text and on_event is not None:
            return await model(messages, on_text_delta=emit_text)
        return await model(messages)

    end_event = {"type": "message_end"}
    try:
        reply = await request(history)
        if recover_overflow is not None and not emitted and not reply.get("content") and is_context_overflow(reply):
            rebuilt = await recover_overflow()
            if rebuilt is not None:
                history = rebuilt
                reply = await request(history)

        if on_event is not None and not stream_text and reply.get("stop_reason") not in ("error", "aborted"):
            blocks = reply["content"]
            if not any(block["type"] == "tool_call" for block in blocks):
                end_event["text"] = "".join(block["text"] for block in blocks if block["type"] == "text")
        return history, reply
    finally:
        if on_event is not None:
            on_event(end_event)


async def run_agent(
    messages, model, tools, *, tool_execution="sequential", tool_definitions=None,
    on_event: Callable[[dict], None] | None = None,
    stream_text: bool = True,
    get_steering_message: Callable[[], dict | None] | None = None,
    get_follow_up_message: Callable[[], dict | None] | None = None,
    context_budget: ContextBudget | None = None,
    compact_context: Callable[[list[dict], int], Awaitable[list[dict] | None]] | None = None,
    extensions: ExtensionAPI | None = None,
    on_tool_batch_completed: Callable[[list[dict]], None] | None = None,
):
    # 独立调用 run_agent 时也可能传入上一次返回的失败回复。
    history = copy.deepcopy([message for _, message in iter_replay(messages)])
    definitions_by_name = {
        definition["name"]: definition
        for definition in (tool_definitions or [])
    }
    pending = get_steering_message() if get_steering_message is not None else None
    completed_count = 0

    async def recover_overflow() -> list[dict] | None:
        if context_budget is None or compact_context is None:
            return None
        if on_event is not None:
            on_event({"type": "context_overflow"})
        rebuilt = await compact_context(history, completed_count)
        if rebuilt is not None:
            estimate = estimate_context_tokens(rebuilt, tool_definitions=tool_definitions)
            if context_budget.exceeded(estimate.tokens):
                raise ContextBudgetExceeded(estimate, context_budget, None)
        return rebuilt

    while True:
        if pending is not None:
            history.append(pending)

        # 每次请求都检查，包括工具回填和排队输入之后的请求。
        can_compact = context_budget is not None and context_budget.auto_compact and compact_context is not None
        if context_budget is not None:
            estimate = estimate_context_tokens(history, tool_definitions=tool_definitions)
            if context_budget.exceeded(estimate.tokens) and can_compact and compact_context is not None:
                # 每次待发请求最多尝试一次。原地续跑，避免重新执行前面的工具。
                rebuilt = await compact_context(history, completed_count)
                can_compact = False
                if rebuilt is not None:
                    history = rebuilt
                    completed_count = 0  # 重建时已由会话层保存完整步骤
                    estimate = estimate_context_tokens(history, tool_definitions=tool_definitions)
            if context_budget.exceeded(estimate.tokens):
                completed = history[:completed_count] if completed_count else None
                raise ContextBudgetExceeded(estimate, context_budget, completed)

        history, reply = await _request_reply(
            model, history, on_event, stream_text=stream_text,
            recover_overflow=recover_overflow if can_compact else None,
        )
        history.append(reply)
        if reply.get("stop_reason") in ("error", "aborted"):
            return history
        calls = [block for block in reply["content"] if block["type"] == "tool_call"]
        if calls:
            truncated = reply.get("stop_reason") == "length"

            async def execute(call):
                return await execute_tool_call(
                    call, tools, definitions_by_name, on_event=on_event, truncated=truncated, extensions=extensions,
                )

            def commit(results: list[dict]) -> None:
                history.extend(results)
                if on_tool_batch_completed is not None:
                    # 后续追加的引导输入不能进入本次快照。
                    on_tool_batch_completed(history.copy())

            if not truncated and tool_execution not in ("sequential", "parallel"):
                raise ValueError(f"未知的工具执行方式：{tool_execution}")
            await _execute_tool_batch(calls, execute, commit, parallel=not truncated and tool_execution == "parallel")

        # 记录已完成的边界，下一条尚未发送的排队消息不能作为历史保存。
        completed_count = len(history)
        pending = get_steering_message() if get_steering_message is not None else None
        if calls or pending is not None:
            continue

        # 只有原本可以结束运行时，才轮到后续任务。
        pending = get_follow_up_message() if get_follow_up_message is not None else None
        if pending is None:
            return history
