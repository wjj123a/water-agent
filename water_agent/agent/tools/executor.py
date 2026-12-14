"""执行工具并按调用顺序提交一批回执。"""

import asyncio
import copy
from collections.abc import Awaitable, Callable

from ..events import notify_observer
from ..hooks import ToolHooks
from ..messages import interrupted_tool_result, validate_text_result
from .progress import tool_progress
from .types import ToolImage, ToolSkipped
from .validation import validate_tool_arguments


async def execute_tool_call(
    call: dict,
    tools: dict,
    definitions_by_name: dict,
    *,
    on_event: Callable[[dict], None] | None = None,
    truncated: bool = False,
    extensions: ToolHooks | None = None,
    image_outputs: dict[str, ToolImage] | None = None,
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
                if isinstance(result, ToolImage):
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


async def execute_tool_batch(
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
        except ToolSkipped:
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
