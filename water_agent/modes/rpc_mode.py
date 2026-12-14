"""通过标准输入和输出收发 JSONL，复用同一个 AgentSession。"""

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Never

from water_agent.agent_session import AgentSession
from water_agent.modes.json_mode import JsonEventWriter, run_json_task, write_json_stdout
from water_agent.modes.print_mode import write_stderr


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
    for field in ("id", "type", "message", "customInstructions"):
        if isinstance(command.get(field), str):
            command[field].encode("utf-8")
    return command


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
            if kind == "get_state":
                respond(cmd, data={
                    "model": session.model_name, "sessionId": session_id, "leafId": session.leaf_id,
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
