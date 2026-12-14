import asyncio
import copy
from collections.abc import Awaitable, Callable
from dataclasses import asdict

from water_agent.agent.events import event_scope, notify_observer
from water_agent.agent.messages import (
    interrupted_tool_result, replay_history, validate_message, validate_text_result,
)
from water_agent.agent.result import AgentResult
from water_agent.compaction import (
    ContextBudget, ContextBudgetExceeded, build_usage_context, estimate_context_tokens, is_context_overflow,
)
from water_agent.providers.model_registry import ModelSpec
from water_agent.extensions import ExtensionAPI
from water_agent.tools.file_mutation import MutationSkipped
from water_agent.tools.progress import tool_progress
from water_agent.tools.read import ReadImage
from water_agent.tools.validation import validate_tool_arguments


async def execute_tool_call(
    call: dict,
    tools: dict,
    definitions_by_name: dict,
    *,
    on_event: Callable[[dict], None] | None = None,
    truncated: bool = False,
    extensions: ExtensionAPI | None = None,
    image_outputs: dict[str, ReadImage] | None = None,
) -> dict:
    name = call["name"]
    identity = {"tool_call_id": call["id"], "tool_name": name}

    def emit(kind: str, **fields: object) -> None:
        if on_event is not None:
            notify_observer(on_event, {"type": kind, **identity, **fields})

    def on_update(text: str) -> None:
        emit("tool_execution_update", partial_result=[{"type": "text", "text": text}])

    emit("tool_execution_start")

    is_error = True
    image = None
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
            with tool_progress(on_update if on_event is not None else None):
                result = await tool(**arguments)
                if isinstance(result, ReadImage):
                    image = result
                    hint = "见后续图片附件" if image_outputs is not None else "当前模型不支持图片输入，仅返回文件信息"
                    content = [{"type": "text", "text": f"{image.description}，{hint}"}]
                else:
                    content = validate_text_result(result)
            is_error = False
        except asyncio.CancelledError:
            emit("tool_execution_end", is_error=True, cancelled=True)
            raise
        except Exception as error:
            content = [{"type": "text", "text": f"发生错误{error}"}]

    if extensions is not None:
        try:
            original = copy.deepcopy(content) if image else None
            content = extensions.process_result(identity, content, is_error)
            if image and original != content:
                image = None
        except Exception as error:
            is_error = True
            content = [{"type": "text", "text": f"扩展处理工具结果失败：{error}"}]
    if image and not is_error and image_outputs is not None:
        image_outputs[call["id"]] = image
    emit("tool_execution_end", is_error=is_error)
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
        try:
            completed[index] = await execute(calls[index])
        except MutationSkipped:
            # 工具已进入等待队列，但尚未执行实际修改。
            started.discard(index)
            raise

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
    model, history, on_event: Callable[[dict], None] | None, *, stream_text: bool, turn: int,
    recover_overflow: Callable[[], Awaitable[list[dict] | None]] | None = None,
) -> tuple[list[dict], dict, str]:
    """在同一次回答中最多恢复一次，已展示的流式内容不能重放。"""
    characters = 0

    def emit_text(delta: str) -> None:
        nonlocal characters
        if on_event is not None and delta:
            characters += len(delta)
            on_event({"type": "text_delta", "delta": delta})
            on_event({"type": "message_update", "turn": turn, "characters": characters})

    async def request(messages: list[dict]) -> dict:
        if stream_text and on_event is not None:
            response = await model(messages, on_text_delta=emit_text)
        else:
            response = await model(messages)
        if validate_message(response)["role"] != "assistant":
            raise ValueError("模型必须返回 assistant 消息")
        return response

    with event_scope(on_event, "message", turn=turn) as end_event:
        reply = await request(history)
        if recover_overflow is not None and not characters and not reply.get("content") and is_context_overflow(reply):
            rebuilt = await recover_overflow()
            if rebuilt is not None:
                history = rebuilt
                reply = await request(history)

        blocks = reply["content"]
        has_calls = any(block["type"] == "tool_call" for block in blocks)
        reason = reply.get("stop_reason") or ("tool_use" if has_calls else "stop")
        end_event["stop_reason"] = reason
        if on_event is not None and not characters and reason not in ("error", "aborted", "content_filter"):
            text = "".join(block["text"] for block in blocks if block["type"] == "text")
            if stream_text and text and not has_calls:
                # 有的适配器接受流式回调，却只返回完整回答。尚未输出时补发一次。
                emit_text(text)
            else:
                on_event({"type": "message_update", "turn": turn, "characters": len(text)})
                if not stream_text and not has_calls and text:
                    end_event["text"] = text
    return history, reply, reason


async def run_agent(
    messages, model, tools, *, tool_execution="sequential", tool_definitions=None,
    on_event: Callable[[dict], None] | None = None,
    stream_text: bool = True,
    get_steering_message: Callable[[], dict | None] | None = None,
    get_follow_up_message: Callable[[], dict | None] | None = None,
    context_budget: ContextBudget | None = None,
    model_spec: ModelSpec | None = None,
    compact_context: Callable[[list[dict], int], Awaitable[list[dict] | None]] | None = None,
    extensions: ExtensionAPI | None = None,
    on_tool_batch_completed: Callable[[list[dict]], None] | None = None,
    emit_agent_events: bool = True,
):
    # AgentSession 需要等最终回答写盘后再发 agent_end。
    task_observer = on_event if emit_agent_events else None
    with event_scope(task_observer, "agent") as task_end:
        if tool_execution not in ("sequential", "parallel"):
            raise ValueError(f"未知的工具执行方式：{tool_execution}")
        # 独立调用 run_agent 时也可能传入上一次返回的失败回复。
        history = copy.deepcopy(replay_history(messages))
        definitions_by_name = {
            definition["name"]: definition
            for definition in (tool_definitions or [])
        }
        pending = get_steering_message() if get_steering_message is not None else None
        completed_count = 0
        turn = 0

        async def recover_overflow() -> list[dict] | None:
            if context_budget is None or compact_context is None:
                return None
            if on_event is not None:
                on_event({"type": "context_overflow"})
            rebuilt = await compact_context(history, completed_count)
            if rebuilt is not None:
                estimate = estimate_context_tokens(rebuilt, tool_definitions=tool_definitions, model=model_spec)
                if context_budget.exceeded(estimate.tokens):
                    raise ContextBudgetExceeded(estimate, context_budget, None)
            return rebuilt

        while True:
            if pending is not None:
                if validate_message(pending)["role"] != "user":
                    raise ValueError("排队输入必须是 user 消息")
                history.append(pending)

            # 每次请求都检查，包括工具回填和排队输入之后的请求。
            can_compact = context_budget is not None and context_budget.auto_compact and compact_context is not None
            if context_budget is not None:
                estimate = estimate_context_tokens(history, tool_definitions=tool_definitions, model=model_spec)
                if context_budget.exceeded(estimate.tokens) and can_compact and compact_context is not None:
                    # 每次待发请求最多尝试一次。原地续跑，避免重新执行前面的工具。
                    rebuilt = await compact_context(history, completed_count)
                    can_compact = False
                    if rebuilt is not None:
                        history = rebuilt
                        completed_count = 0  # 重建时已由会话层保存完整步骤
                        estimate = estimate_context_tokens(history, tool_definitions=tool_definitions, model=model_spec)
                if context_budget.exceeded(estimate.tokens):
                    completed = history[:completed_count] if completed_count else None
                    raise ContextBudgetExceeded(estimate, context_budget, completed)

            turn += 1
            with event_scope(on_event, "turn", turn=turn) as turn_end:
                history, reply, reason = await _request_reply(
                    model, history, on_event, stream_text=stream_text, turn=turn,
                    recover_overflow=recover_overflow if can_compact else None,
                )
                if model_spec and reply.get("usage") and reason not in ("error", "aborted"):
                    source = build_usage_context(model_spec, tool_definitions, history)
                    reply = {**reply, "usage_context": asdict(source)}
                history.append(reply)
                turn_end["stop_reason"] = reason
                if reason in ("error", "aborted"):
                    break
                calls = [block for block in reply["content"] if block["type"] == "tool_call"]
                if calls:
                    truncated = reply.get("stop_reason") == "length"
                    images: dict[str, ReadImage] = {}
                    vision = model_spec is not None and "image" in model_spec.input_types

                    async def execute(call):
                        return await execute_tool_call(
                            call, tools, definitions_by_name, on_event=on_event, truncated=truncated, extensions=extensions,
                            image_outputs=images if vision else None,
                        )

                    def commit(results: list[dict]) -> None:
                        history.extend(results)
                        # 先配齐全部工具结果，再按调用顺序走已有的跨协议用户图片通道。
                        attachments = []
                        for index, result in enumerate(results, 1):
                            if image := images.get(result["tool_call_id"]):
                                attachments.extend([{"type": "text", "text": f"第 {index} 个工具结果附图"}, image.block])
                        if attachments:
                            history.append({"role": "user", "is_tool_attachment": True, "content": attachments})
                        if on_tool_batch_completed is not None:
                            # 后续追加的引导输入不能进入本次快照。
                            on_tool_batch_completed(history.copy())

                    # 仅检查本批实际调用的工具，下一轮重新判断。
                    requires_serial = extensions is not None and any(
                        call["name"] in extensions.sequential_tools for call in calls
                    )
                    parallel = tool_execution == "parallel" and not truncated and not requires_serial
                    await _execute_tool_batch(calls, execute, commit, parallel=parallel)

            # 记录已完成的边界，下一条尚未发送的排队消息不能作为历史保存。
            completed_count = len(history)
            pending = get_steering_message() if get_steering_message is not None else None
            if calls or pending is not None:
                continue

            # 只有原本可以结束运行时，才轮到后续任务。
            pending = get_follow_up_message() if get_follow_up_message is not None else None
            if pending is None:
                break

        if task_observer is not None:
            task_end.update(AgentResult.from_history(history).end_event())
        return history
