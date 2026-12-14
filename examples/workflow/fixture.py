"""完整工作流验收用的临时项目和受限测试工具。"""

import json
import os
import subprocess
import sys
from pathlib import Path

from water_agent import ExtensionAPI
from water_agent.coding_agent.tools.shell.runner import run_shell

TOOLS = ["find", "read", "edit", "run_tests"]
TASK = "修复项目里加法的错误，按 AGENTS.md 要求操作，实际运行测试并汇报结果。"
BROKEN = "def add(a, b):\n    return a - b\n"
FIXED = BROKEN.replace("a - b", "a + b")
TESTS = """import unittest
from calc import add


class AdditionTests(unittest.TestCase):
    def test_positive(self):
        self.assertEqual(add(7, 5), 12)

    def test_negative(self):
        self.assertEqual(add(-3, 2), -1)
"""
GUIDE = """本项目的验收标记是 WF-42。修复时先用 find 搜索 *.py，再分别 read 测试和实现。
只用 edit 把加法函数中错误的运算符改正确，保留其余字符。不要修改测试文件。
修改后调用 run_tests 执行项目测试。最终用一句中文报告验收标记、文件、改动和实际通过的测试数量。
后续关于历史的提问直接基于会话回答。
"""
COMMAND = [sys.executable, "-I", "-B", "-m", "unittest", "discover", "-s", ".", "-p", "test_calc.py", "-v"]


def seed(work: Path) -> None:
    work.mkdir(parents=True, exist_ok=False)
    config = work / ".water_agent"
    config.mkdir()
    settings = {"model_name": "workflow-test", "enabled_tools": TOOLS}
    (config / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    for name, text in (("calc.py", BROKEN), ("test_calc.py", TESTS), ("AGENTS.md", GUIDE)):
        (work / name).write_text(text, encoding="utf-8", newline="\n")


def _test_env(work: Path) -> dict[str, str]:
    # 只执行样例的两种已知实现，测试子进程无需模型凭据。
    if (work / "test_calc.py").read_text(encoding="utf-8") != TESTS:
        raise ValueError("测试文件已变化")
    if (work / "calc.py").read_text(encoding="utf-8") not in (BROKEN, FIXED):
        raise ValueError("拒绝执行非预期代码")
    return {k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP", "PATH") if k in os.environ}


def check_tests(work: Path, *, expect_success: bool) -> str:
    """由验收程序独立核验，不能只相信模型的文字结论。"""
    result = subprocess.run(COMMAND, cwd=work, env=_test_env(work), capture_output=True, timeout=15)
    output = result.stderr.decode("utf-8", errors="replace")
    expected = "OK" if expect_success else "FAILED (failures=2)"
    if result.returncode != (0 if expect_success else 1) or "Ran 2 tests" not in output or expected not in output:
        raise AssertionError(f"样例项目测试结果与预期不符，{output}")
    return output


def register(api: ExtensionAPI) -> None:
    work = api.cwd

    def restrict(event: dict) -> dict | None:
        tool, args = event["tool_name"], event["arguments"]
        path = (work / args.get("path", ".")).resolve()
        if tool == "find" and path == work and args.get("pattern") in ("*.py", "**/*.py"):
            return None
        if tool == "read" and path in (work / "calc.py", work / "test_calc.py", work / "AGENTS.md"):
            return None
        if tool == "edit" and path == work / "calc.py":
            return None
        if tool == "run_tests" and not args:
            return None
        return {"block": True, "reason": "本次验收只允许查找 Python 文件、读样例、编辑 calc.py 和运行固定测试"}

    async def run_tests() -> list[dict]:
        return await run_shell(COMMAND, cwd=work, env=_test_env(work), timeout=15)

    api.on("tool_call", restrict)
    api.register_tool({
        "name": "run_tests", "description": "运行此项目的 unittest 测试，返回退出码和测试报告。",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }, run_tests)
