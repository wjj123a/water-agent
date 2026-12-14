"""在仓库根目录运行 python -m examples.sdk_demo。使用 Agnes 国内站和临时工作区。"""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent import create_agent


def show_event(event: dict) -> None:
    if event["type"] == "tool_execution_start":
        print("正在调用", event["tool_name"])
    elif event["type"] == "text_delta":
        print(event["delta"], end="", flush=True)


async def main() -> None:
    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "demo.txt").write_text("WATER_SDK_627", encoding="utf-8")
        async with create_agent(agnes=True, cwd=root, enabled_tools=["read"], session_dir="logs") as agent:
            unsubscribe = agent.subscribe(show_event)
            result = await agent.prompt("请调用 read 读取 demo.txt，只输出文件中的代号。")
            unsubscribe()
            print()
            if not result.ok:
                raise RuntimeError(result.error)
            path = agent.session_file
            if path is None:
                raise RuntimeError("会话没有保存")

        async with create_agent(agnes=True, cwd=root, resume=path) as restored:
            answer = await restored.prompt("请仅复述刚才文件中的代号。")
            if not answer.ok:
                raise RuntimeError(answer.error)
            print("恢复会话后的回答", answer.text)


if __name__ == "__main__":
    asyncio.run(main())
