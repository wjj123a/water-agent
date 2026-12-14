"""模型轮次与工具调用的生命周期。"""

import copy
from collections.abc import Awaitable, Callable
from dataclasses import asdict

from water_agent.ai.messages import validate_message
from water_agent.ai.models import ModelSpec
from water_agent.ai.usage import build_usage_context

from .events import event_scope
from .hooks import ContextPolicy, ToolHooks
from .messages import replay_history
from .result import AgentResult
from .tools.executor import execute_tool_batch, execute_tool_call
from .tools.types import ToolImage


async def _request_reply(
    model, history, on_event: Callable[[dict], None] | None, *, stream_text: bool, turn: int,
    recover_overflow: Callable[[dict], Awaitable[list[dict] | None]] | None = None,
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
        if recover_overflow is not None and not characters and not reply.get("content"):
            rebuilt = await recover_overflow(reply)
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
    context_budget: ContextPolicy | None = None,
    model_spec: ModelSpec | None = None,
    compact_context: Callable[[list[dict], int], Awaitable[list[dict] | None]] | None = None,
    extensions: ToolHooks | None = None,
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

        async def recover_overflow(reply: dict) -> list[dict] | None:
            if context_budget is None or compact_context is None or not context_budget.is_overflow(reply):
                return None
            if on_event is not None:
                on_event({"type": "context_overflow"})
            rebuilt = await compact_context(history, completed_count)
            if rebuilt is not None:
                context_budget.needs_compaction(rebuilt, tool_definitions, model_spec, 0, can_compact=False)
            return rebuilt

        while True:
            if pending is not None:
                if validate_message(pending)["role"] != "user":
                    raise ValueError("排队输入必须是 user 消息")
                history.append(pending)

            # 每次请求都检查，包括工具回填和排队输入之后的请求。
            can_compact = context_budget is not None and context_budget.auto_compact and compact_context is not None
            if context_budget is not None and context_budget.needs_compaction(
                history, tool_definitions, model_spec, completed_count, can_compact=can_compact,
            ):
                # 同一轮只重建一次，重建前的完整步骤由调用方保存。
                assert compact_context is not None
                rebuilt = await compact_context(history, completed_count)
                can_compact = False
                if rebuilt is not None:
                    history, completed_count = rebuilt, 0
                context_budget.needs_compaction(history, tool_definitions, model_spec, completed_count, can_compact=False)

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
                    images: dict[str, ToolImage] = {}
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
                    await execute_tool_batch(calls, execute, commit, parallel=parallel)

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
