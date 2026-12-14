"""从仓库根目录运行 uv run python -m examples.workflow.verify，使用 Agnes 国内站。"""

import json
import os
import secrets
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.coding_agent.context.context_files import load_project_context_files
from water_agent.coding_agent.session.store import SessionStore

from . import fixture


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify() -> None:
    key = os.environ.get("AGNES_API_KEY", "")
    require(bool(key.strip()), "请先设置 AGNES_API_KEY")
    with TemporaryDirectory(prefix="water-workflow-") as temp:
        root = Path(temp).resolve()
        home, work, logs = root / "home", root / "work", root / "sessions"
        home.mkdir()
        fixture.seed(work)
        context = load_project_context_files(work, home / ".water_agent")
        require([item["path"] for item in context] == [str(work / "AGENTS.md")], "临时工作区存在额外目录说明")
        fixture.check_tests(work, expect_success=False)
        print("修复前，两项加法测试都失败。", flush=True)

        env = dict(os.environ, HOME=str(home), USERPROFILE=str(home), PYTHONUTF8="1")
        base = [sys.executable, "-X", "utf8", "-B", "-m", "water_agent", "--agnes", "--approve",
                "--cwd", str(work), "--session-dir", str(logs), "--no-skills", "--no-packages",
                "--no-prompt-templates"]

        def invoke(args: list[str], lines: list[str]) -> str:
            source = root / "input.txt"
            source.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            with source.open("rb") as stdin:
                result = subprocess.run([*base, *args], stdin=stdin, capture_output=True, env=env, timeout=180)
            require(key.encode() not in result.stdout + result.stderr, "终端输出包含不应输出的凭据")
            require(result.returncode == 0, f"CLI 退出码 {result.returncode}")
            return result.stdout.decode("utf-8")

        marker = "REVIEW-" + secrets.token_hex(4)
        question = f"这次复核编号是 {marker}。请记住它，只回复这个编号，无需调用工具。"
        invoke(["--interactive", "--stream", "-e", str(Path(fixture.__file__).resolve())],
               [fixture.TASK, question, "/exit"])
        files = list(logs.glob("*.jsonl"))
        require(len(files) == 1, "首次运行应产生一个会话文件")
        path = files[0]
        before = path.read_bytes()
        require(key.encode() not in before, "会话包含不应保存的凭据")
        store = SessionStore.open_for_workspace(path, cwd=work)
        messages = store.get_messages()
        require((work / "calc.py").read_text(encoding="utf-8") == fixture.FIXED, "加法函数未按预期修复")
        fixture.check_tests(work, expect_success=True)
        print("修复后，独立复跑两项测试，全部通过。", flush=True)

        calls = {b["id"]: b for m in messages if m["role"] == "assistant"
                 for b in m["content"] if b["type"] == "tool_call"}
        results = [m for m in messages if m["role"] == "tool_result"]
        require(len(results) == len(calls) and set(calls) == {m["tool_call_id"] for m in results},
                "工具调用和返回结果未配对")
        completed = []
        for result in results:
            call = calls[result["tool_call_id"]]
            require(result["tool_name"] == call["name"], "工具名与调用不符")
            if result["is_error"]:
                continue
            name = result["tool_name"]
            if name == "run_tests":
                require("Ran 2 tests" in result["content"][0]["text"] and "OK" in result["content"][0]["text"],
                        "Agent 没有拿到通过的测试报告")
            completed.append(name)
        require(set(fixture.TOOLS) <= set(completed), f"缺少成功的工具调用，已完成 {completed}")
        require(completed.index("edit") < completed.index("run_tests"), "修改后未执行项目测试")
        require("WF-42" in messages[-3]["content"][0]["text"], "修复报告缺少项目标记")
        require(messages[-2]["content"][0]["text"] == question and marker in messages[-1]["content"][0]["text"],
                "同会话追问未生效")
        print("工具调用与结果已配对，交互追问已落盘。", flush=True)

        # 重启后关闭工具，且不在新问题中重复复核编号。
        resume = "根据之前的对话，写出复核编号、修改的 Python 文件名和通过的测试数量。用阿拉伯数字，一行回答。"
        output = invoke(["--continue", "--mode", "json", "--no-tools", resume], [])
        events = [json.loads(line) for line in output.splitlines()]
        require(events[0]["id"] == store.header["id"] and events[-1].get("ok") is True, "恢复了错误的会话或请求失败")
        answer = events[-1]["text"]
        require(marker in answer and "calc.py" in answer and "2" in answer.replace(marker, ""),
                "恢复后的回答未包含原复核编号、修改文件和测试数量")
        after = path.read_bytes()
        require(key.encode() not in after and after.startswith(before), "会话未安全追加")
        require(len(SessionStore.open(path).get_messages()) == len(messages) + 2, "恢复后应新增一问一答")
        print("新进程通过 --continue 恢复原会话，关闭工具后仍能复述复核编号、calc.py 和两项测试。")


if __name__ == "__main__":
    verify()
