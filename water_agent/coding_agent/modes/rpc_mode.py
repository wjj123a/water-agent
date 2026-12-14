"""通过标准输入和输出收发 JSONL，复用同一个 AgentSession。"""

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Literal, Never

from water_agent.coding_agent.modes.json_mode import JsonEventWriter, run_json_task, write_json_stdout
from water_agent.coding_agent.modes.print_mode import write_stderr
from water_agent.coding_agent.session.export import WARNING, export_session
from water_agent.coding_agent.session.session import AgentSession


async def read_rpc_line() -> bytes | str:
    source = getattr(sys.stdin, "buffer", sys.stdin)
    return await asyncio.to_thread(source.readline)


def _reject_constant(value: str) -> Never:
    raise ValueError("JSON 不允许非有限数值")


def _parse_command(line: bytes | str) -> dict:
    if isinstance(line, bytes):
        line = line.decode("utf-8")
    command = json.loads(line, parse_constant=_reject_constant)
    if not isinstance(command, dict):
        raise ValueError("命令必须是 JSON 对象")
    if "id" in command and not isinstance(command["id"], str):
        raise ValueError("命令 ID 必须为字符串")
    # JSON 转义可能产生不能写回 UTF-8 的孤立代理码点。
    for field in ("id", "type", "message", "customInstructions", "since", "entryId", "provider",
                  "model", "modelId", "sessionPath", "outputPath", "name"):
        if isinstance(command.get(field), str):
            command[field].encode("utf-8")
    return command


_QUERIES = {"get_messages", "get_entries", "get_tree", "get_last_assistant_text", "get_available_models",
            "get_session_stats", "get_fork_messages", "clear_queue"}
_CONTROLS = {"set_model", "new_session", "switch_session", "branch", "navigate_tree", "fork", "clone",
             "set_session_name", "export_html", "export_jsonl"}


def _text(cmd: dict, key: str) -> str:
    value = cmd.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} 必须为非空字符串")
    return value


def _query(session: AgentSession, cmd: dict) -> dict:
    kind = cmd["type"]
    if kind == "get_messages":
        return {"messages": session.get_messages(offset=cmd.get("offset", 0), limit=cmd.get("limit"))}
    if kind == "get_entries":
        entries = session.get_entries(since=cmd.get("since"), limit=cmd.get("limit"))
        return {"entries": entries, "leafId": session.leaf_id}
    if kind == "get_tree":
        return {"tree": session.get_tree(), "leafId": session.leaf_id}
    if kind == "get_last_assistant_text":
        return {"text": session.get_last_assistant_text()}
    if kind == "get_available_models":
        return {"models": session.get_available_models()}
    if kind == "get_session_stats":
        stats = session.get_session_stats()
        def camel(key: str) -> str:
            first, *rest = key.split("_")
            return first + "".join(part.title() for part in rest)
        return {camel(key): value for key, value in stats.items()}
    if kind == "get_fork_messages":
        return {"messages": [{"entryId": row["entry_id"], "text": row["text"]} for row in session.get_fork_messages()]}
    if kind == "clear_queue":
        return session.clear_queue()
    raise ValueError("未知会话查询")


async def _control(session: AgentSession, cmd: dict) -> dict:
    kind = cmd["type"]
    extra = {}
    if kind == "set_model":
        if "model" in cmd:
            name = _text(cmd, "model")
        else:
            provider, model_id = _text(cmd, "provider"), _text(cmd, "modelId")
            choices = [m["name"] for m in session.get_available_models()
                       if m.get("provider") == provider and m.get("model_id") == model_id]
            if len(choices) > 1:
                raise ValueError("多个别名匹配，请通过 model 指定名称")
            name = choices[0] if choices else f"{provider}::{model_id}"
        await session.switch_model(name)
        spec = session.model_spec
        return {"name": session.model_name, "provider": spec.provider if spec else None,
                "modelId": spec.model_id if spec else session.model_name}
    if kind == "set_session_name":
        session.set_session_name(_text(cmd, "name"))
        return {"name": session.session_name}
    if kind in ("export_html", "export_jsonl"):
        fmt: Literal["html", "jsonl"] = "html" if kind == "export_html" else "jsonl"
        path = export_session(session, _text(cmd, "outputPath"), fmt)
        return {"path": str(path), "warning": WARNING}
    if kind == "new_session":
        session.reset()
    elif kind == "switch_session":
        await session.switch_session(_text(cmd, "sessionPath"))
    elif kind == "clone":
        session.clone()
    elif kind == "fork":
        target = _text(cmd, "entryId")
        extra["text"] = next((m["text"] for m in session.get_fork_messages() if m["entry_id"] == target), "")
        session.fork(target)
    elif kind in ("branch", "navigate_tree"):
        target = _text(cmd, "entryId")
        old = session.leaf_id
        summarize = cmd.get("summarize", False)
        if type(summarize) is not bool:
            raise ValueError("summarize 必须为布尔值")
        focus = _text(cmd, "customInstructions") if "customInstructions" in cmd else None
        selected = await session.navigate_tree(target, summarize=summarize, custom_instructions=focus)
        if selected is None and old != target:
            return {"cancelled": True, "leafId": old}
    return {**extra, "cancelled": False, "sessionId": session.session_id, "leafId": session.leaf_id,
            "sessionFile": str(session.session_file) if session.session_file else None}


async def run_rpc_mode(
    session: AgentSession,
    *,
    session_id: str | None = None,
    stream: bool = True,
    read_line: Callable[[], Awaitable[bytes | str]] = read_rpc_line,
    write: Callable[[str], None] = write_json_stdout,
    write_error: Callable[[str], None] = write_stderr,
) -> int:
    """串行处理命令，模型请求和手动压缩在独立任务中运行，允许中途取消。"""
    emit = JsonEventWriter(write)
    original_id = session.session_id

    def current_id() -> str:
        return session_id if session_id and session.session_id == original_id else session.session_id

    active: asyncio.Task[None] | None = None
    operation = ""
    auto_compacting = False

    def forward(event: dict) -> None:
        nonlocal auto_compacting
        if event["type"] == "auto_compaction_start":
            auto_compacting = True
        elif event["type"] in ("auto_compaction_end", "agent_end"):
            auto_compacting = False
        emit(event)

    def respond(cmd: dict, *, data: dict | None = None, error: str | None = None) -> None:
        kind = cmd.get("type")
        record: dict = {"type": "response", "command": kind if isinstance(kind, str) else "parse",
                        "success": error is None}
        if "id" in cmd:
            record["id"] = cmd["id"]
        if error is not None:
            record["error"] = error
        elif data is not None:
            record["data"] = data
        emit(record)

    async def control(cmd: dict) -> None:
        try:
            result = await _control(session, cmd)
        except asyncio.CancelledError:
            respond(cmd, error="会话操作已取消")
            raise
        except (ValueError, RuntimeError, OSError) as error:
            respond(cmd, error=str(error))
        except Exception as error:
            respond(cmd, error=f"会话操作失败（{type(error).__name__}）")
        else:
            respond(cmd, data=result)

    async def prompt(message: str) -> None:
        submit = partial(session.prompt, message, stream_text=stream)
        try:
            end = await run_json_task(submit, emit=forward, write_error=write_error)
        except asyncio.CancelledError:
            emit({"type": "agent_settled", "aborted": True})
            raise
        emit({"type": "agent_settled", "aborted": end["stop_reason"] == "aborted"})

    async def compact(cmd: dict) -> None:
        try:
            node = await session.compact(
                keep_recent_tokens=cmd.get("keepRecentTokens", 20_000),
                custom_instructions=cmd.get("customInstructions"),
            )
        except asyncio.CancelledError:
            respond(cmd, error="压缩已取消")
            raise
        except (ValueError, RuntimeError, OSError) as error:
            respond(cmd, error=str(error))
        else:
            respond(cmd, data={"nodeId": node})

    try:
        while True:
            line = await read_line()
            if not line:
                break
            if active is not None and active.done():
                active.result()
                active = None
            try:
                cmd = _parse_command(line)
            except (ValueError, RecursionError):
                respond({}, error="无法解析命令，请提供 UTF-8 JSON 对象和可选的字符串 ID")
                continue

            kind = cmd.get("type")
            if not isinstance(kind, str):
                respond(cmd, error="未知命令或缺少 type")
            elif kind in _QUERIES:
                try:
                    data = _query(session, cmd)
                    if kind == "get_session_stats":
                        data["sessionId"] = current_id()
                    respond(cmd, data=data)
                except RecursionError:
                    respond(cmd, error="会话树过深，请通过 get_entries 增量读取")
                except (ValueError, RuntimeError, OSError) as error:
                    respond(cmd, error=str(error))
            elif kind in _CONTROLS:
                if active is not None:
                    respond(cmd, error="请等待当前任务完成或先发送 abort")
                else:
                    operation = kind
                    active = asyncio.create_task(control(cmd))
                    await asyncio.sleep(0)
            elif kind == "get_state":
                respond(cmd, data={
                    "model": session.model_name, "sessionId": current_id(), "leafId": session.leaf_id,
                    "sessionName": session.session_name,
                    "sessionFile": str(session.session_file) if session.session_file else None,
                    "messageCount": len(session.messages),
                    "isStreaming": active is not None and operation == "prompt",
                    "isCompacting": auto_compacting or (active is not None and operation == "compact"),
                })
            elif kind == "abort":
                if active is not None:
                    active.cancel()
                    await asyncio.gather(active, return_exceptions=True)
                    active = None
                respond(cmd)
            elif kind == "compact":
                if active is not None:
                    respond(cmd, error="请等待当前任务完成或先发送 abort")
                elif "customInstructions" in cmd and not isinstance(cmd["customInstructions"], str):
                    respond(cmd, error="customInstructions 必须为字符串")
                else:
                    operation = "compact"
                    active = asyncio.create_task(compact(cmd))
                    await asyncio.sleep(0)
            elif kind in ("prompt", "steer", "follow_up"):
                message = cmd.get("message")
                behavior = cmd.get("streamingBehavior")
                if not isinstance(message, str) or not message.strip():
                    respond(cmd, error="message 必须为非空文本")
                elif "images" in cmd:
                    respond(cmd, error="当前 RPC 仅支持文本输入")
                elif behavior not in (None, "steer", "followUp"):
                    respond(cmd, error="streamingBehavior 必须为 steer 或 followUp")
                elif active is None and kind == "prompt":
                    respond(cmd, data={"disposition": "started"})
                    operation = "prompt"
                    active = asyncio.create_task(prompt(message))
                    # 先进入任务，使紧随其后的 abort 可以等待任务的清理逻辑。
                    await asyncio.sleep(0)
                elif active is None or operation != "prompt":
                    respond(cmd, error="仅在提问运行期间接受排队输入")
                elif kind == "prompt" and behavior is None:
                    respond(cmd, error="任务正在运行，请指定 streamingBehavior 或先发送 abort")
                else:
                    try:
                        if kind == "follow_up" or (kind == "prompt" and behavior == "followUp"):
                            session.follow_up(message)
                        else:
                            session.steer(message)
                    except (ValueError, OSError) as error:
                        respond(cmd, error=str(error))
                    else:
                        respond(cmd, data={"disposition": "queued"})
            else:
                respond(cmd, error="未知命令或缺少 type")

        # 正常 EOF 等待已接受的任务完成，避免截断管道模式的最后一个回答。
        if active is not None:
            await active
        return 0
    finally:
        if active is not None and not active.done():
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)
