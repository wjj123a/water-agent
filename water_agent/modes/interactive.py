import asyncio
from collections.abc import Callable

from water_agent.agent_session import AgentSession


async def run_interactive(
    session: AgentSession,
    *,
    read_line: Callable[[str], str] = input,
    write_line: Callable[[str], None] = print,
) -> None:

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
            history = await session.prompt(text)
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

        # 6. 提取文本内容
        answer = "".join(
            block["text"]
            for block in reply["content"]
            if block["type"] == "text"
        )

        # 7. 输出模型回复
        write_line(f"Agent：{answer}")