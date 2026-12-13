import asyncio
from collections.abc import Callable

from water_agent.agent_session import AgentSession
from water_agent.modes.events import EventDispatcher
from water_agent.modes.streaming import TextStreamPrinter, ToolStatusPrinter, write_stdout_line


async def run_interactive(
    session: AgentSession,
    *,
    read_line: Callable[[str], str] = input,
    write_line: Callable[[str], None] = write_stdout_line,
    write_chunk: Callable[[str], None] | None = None,
) -> None:
    tool_printer = ToolStatusPrinter(write_line)
    handlers: dict[str, Callable[[dict], None]] = {
        "tool_execution_start": tool_printer,
        "tool_execution_end": tool_printer,
    }
    if write_chunk is not None:
        text_printer = TextStreamPrinter(write_chunk, prefix="Agent：")
        handlers["text_delta"] = text_printer
        handlers["message_end"] = text_printer
    handle_event = EventDispatcher(handlers)

    while True:
        # 1. 等待用户输入
        try:
            text = await asyncio.to_thread(
                read_line, "你："
            )
        except EOFError:
            return

        # 2. 处理退出命令和空输入
        command = text.strip()

        if command == "/exit":
            return

        if not command:
            continue

        # 3. 将用户输入交给会话
        try:
            history = await session.prompt(
                text,
                on_event=handle_event,
                stream_text=write_chunk is not None,
            )
        except Exception as error:
            write_line(f"错误：{error}")
            continue

        # 4. 获取最后一条助手消息
        reply = history[-1]

        # 5. 处理模型请求失败或中止
        if reply.get("stop_reason") in ("error", "aborted"):
            reason = reply.get("error_message") or "模型请求失败或中止"
            write_line(f"错误：{reason}")
            continue

        if write_chunk is not None:
            continue

        # 非流式模式在整条消息返回后输出一次。
        answer = "".join(
            block["text"]
            for block in reply["content"]
            if block["type"] == "text"
        )

        write_line(f"Agent：{answer}")
