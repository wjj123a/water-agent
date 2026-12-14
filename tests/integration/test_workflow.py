"""通过真实应用入口验收同一次修复，只替换模型服务。"""

import asyncio
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from examples.workflow import fixture
from water_agent import create_agent
from water_agent.coding_agent.context.context_files import load_project_context_files
from water_agent.coding_agent.context.system_prompt import build_system_prompt
from water_agent.coding_agent.main import main
from water_agent.coding_agent.session.store import SessionStore

REPORT = "WF-42 已修复 calc.py，2 个测试通过。"
SUMMARY = "## 目标\n修复加法\n## 约束与偏好\nWF-42\n## 进展\n两项通过\n## 关键决策\n改用加号\n## 下一步\n复核\n## 关键上下文\ncalc.py"
PREFIX = "## 本轮请求\n分支复核\n## 本轮进展\n已复核\n## 待处理\n无"


async def chunks(item):
    """把同一工具的 JSON 参数拆成两段，模拟 OpenAI 流。"""
    if isinstance(item, str):
        for text, reason in ((item[:2], None), (item[2:], "stop")):
            yield NS(choices=[NS(delta=NS(content=text, tool_calls=None), finish_reason=reason)])
    else:
        call_id, name, args = item
        data = json.dumps(args)
        for index, part in enumerate((data[:2], data[2:])):
            call = NS(index=0, id=call_id if not index else None,
                      function=NS(name=name if not index else None, arguments=part))
            yield NS(choices=[NS(delta=NS(content=None, tool_calls=[call]),
                                 finish_reason="tool_calls" if index else None)])


def scripted(items):
    pending = iter(items)

    async def create(**request):
        item = next(pending)
        if request.get("stream"):
            return chunks(item)
        return NS(choices=[NS(message=NS(content=item, tool_calls=[]), finish_reason="stop")])

    api = NS(create=AsyncMock(side_effect=create))
    client = NS(chat=NS(completions=api), close=AsyncMock())
    return Mock(return_value=client), api.create


def steps():
    return [
        ("c1", "find", {"pattern":"*.py"}),
        ("c2", "read", {"path":"test_calc.py"}),
        ("c3", "read", {"path":"calc.py"}),
        ("c4", "edit", {"path":"calc.py", "edits":[{"oldText":"return a - b","newText":"return a + b"}]}),
        ("c5", "run_tests", {}),
        REPORT,
    ]


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.home = self.root / "home"
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY":"test-only"}))
        self.extension = Path(fixture.__file__).resolve()

    def invoke(self, work, mode, items, task=fixture.TASK, *, resume=False, script=None):
        factory, create = scripted(items)
        logs = work.parent / "sessions"
        events = []
        if mode == "sdk":
            async def run():
                prompt = build_system_prompt(None, None, load_project_context_files(work, self.home / ".water_agent"))
                async with create_agent("workflow-test", cwd=work, session_dir=logs, enabled_tools=fixture.TOOLS,
                                        system_prompt=prompt, extensions=[fixture.register],
                                        client_factory=factory) as agent:
                    agent.subscribe(events.append)
                    result = await agent.prompt(task)
                    self.assertTrue(result.ok)
                    return result.text
            output = asyncio.run(run())
        else:
            argv = ["--cwd", str(work), "--session-dir", str(logs), "--approve", "--stream", "-e", str(self.extension)]
            if resume:
                argv.append("--continue")
            lines = ""
            if mode == "interactive":
                argv.append("--interactive")
                lines = script or f"{task}\n/exit\n"
            elif mode == "rpc":
                argv.extend(["--mode", "rpc"])
                lines = json.dumps({"type":"prompt", "id":"q", "message":task}) + "\n"
            elif mode == "json":
                argv.extend(["--mode","json",task])
            else:
                argv.extend(["--print", task])
            # 使用真实普通文件，使交互循环按行等待每轮结束。
            source = work.parent / "input.txt"
            source.write_text(lines, encoding="utf-8")
            with source.open(encoding="utf-8") as stdin, patch.object(sys, "stdin", stdin), \
                    redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                code = main(argv, client_factory=factory)
            self.assertEqual(code, 0, err.getvalue())
            output = out.getvalue()
            if mode in ("json","rpc"):
                events = [json.loads(line) for line in output.splitlines()]
                if mode == "rpc":
                    self.assertEqual(events[0]["id"], "q")
                    self.assertTrue(events[0]["success"])
                    self.assertEqual(events[-1]["type"], "agent_settled")
                output = next(e["text"] for e in events if e["type"] == "agent_end")
        factory.return_value.close.assert_awaited_once()
        path, = logs.glob("*.jsonl")
        return output, events, [c.kwargs for c in create.await_args_list], SessionStore.open(path)

    def test_same_streaming_repair_across_five_entry_points(self):
        expected_calls = steps()[:-1]
        for mode in ("interactive","print","json","rpc","sdk"):
            with self.subTest(mode=mode):
                work = self.root / mode / "work"
                fixture.seed(work)
                self.assertIn("FAILED", fixture.check_tests(work, expect_success=False))
                output, events, requests, store = self.invoke(work, mode, steps())
                self.assertIn(REPORT, output)
                self.assertEqual((work / "calc.py").read_text(), fixture.FIXED)
                self.assertIn("OK", fixture.check_tests(work, expect_success=True))
                self.assertEqual(len(requests), 6)
                self.assertTrue(all(r.get("stream") and r["model"] == "workflow-test" for r in requests))
                self.assertEqual(store.model_name, "workflow-test")
                self.assertCountEqual([t["function"]["name"] for t in requests[0]["tools"]], fixture.TOOLS)
                self.assertIn("WF-42", requests[0]["messages"][0]["content"])
                self.assertEqual(requests[0]["messages"][-1]["content"], fixture.TASK)
                saved = store.get_messages()
                self.assertEqual([m["role"] for m in saved], ["user"] + ["assistant","tool_result"]*5 + ["assistant"])
                self.assertEqual(saved[-1]["content"][0]["text"], REPORT)
                for i, (call_id, name, arguments) in enumerate(expected_calls):
                    call, result = saved[1+2*i:3+2*i]
                    self.assertEqual(call["content"][0], {"type":"tool_call", "id":call_id, "name":name, "arguments":arguments})
                    self.assertFalse(result["is_error"])
                    self.assertEqual(result["tool_call_id"], call_id)
                    wire = requests[i+1]["messages"]
                    self.assertEqual(wire[-2]["tool_calls"][0]["id"], call_id)
                    self.assertEqual(wire[-1], {"role":"tool", "tool_call_id":call_id, "content":result["content"][0]["text"]})
                self.assertIn("calc.py", saved[2]["content"][0]["text"])
                self.assertIn("return a - b", saved[6]["content"][0]["text"])
                self.assertIn("Successfully replaced", saved[8]["content"][0]["text"])
                self.assertIn("Ran 2 tests", saved[10]["content"][0]["text"])
                if mode == "interactive":
                    self.assertEqual(output.count("[已完成]"), 5)
                elif mode == "print":
                    self.assertEqual(output.strip(), REPORT)
                else:
                    self.assertEqual([e["tool_call_id"] for e in events if e["type"]=="tool_execution_end"],
                                     [c[0] for c in expected_calls])
                    self.assertEqual("".join(e["delta"] for e in events if e["type"]=="text_delta"), REPORT)
                    self.assertTrue(next(e for e in events if e["type"]=="agent_end")["ok"])

    def test_failed_tests_are_returned_then_fixed_without_losing_history(self):
        work = self.root / "work"
        fixture.seed(work)
        plan = [("bad", "run_tests", {}), ("blocked", "edit", {"path":"test_calc.py",
                "edits":[{"oldText":"12","newText":"2"}]}), *steps()]
        _, events, requests, store = self.invoke(work, "json", plan)
        self.assertIn("FAILED", requests[1]["messages"][-1]["content"])
        self.assertEqual(requests[2]["messages"][-1]["tool_call_id"], "blocked")
        self.assertEqual([e["is_error"] for e in events if e["type"]=="tool_execution_end"], [True,True]+[False]*5)
        self.assertEqual(store.get_messages()[-1]["content"][0]["text"], REPORT)
        self.assertEqual((work / "test_calc.py").read_text(), fixture.TESTS)

    def test_continue_branch_compact_and_resume_from_saved_tree(self):
        work = self.root / "work"
        fixture.seed(work)
        script = f"{fixture.TASK}\n记住原分支标记 ALPHA\n/exit\n"
        _, _, requests, first = self.invoke(work, "interactive", [*steps(), "已记住 ALPHA"], script=script)
        self.assertIn(REPORT, requests[-1]["messages"][-2]["content"])
        _, _, requests, reopened = self.invoke(work, "print", ["恢复 ALPHA"], "上次修改了什么？", resume=True)
        self.assertEqual(first.header["id"], reopened.header["id"])
        history = requests[0]["messages"]
        self.assertIn("ALPHA", history[-2]["content"])
        self.assertIn(fixture.TASK, history[1]["content"])
        results = {m["tool_call_id"]: m["content"] for m in history if m["role"] == "tool"}
        self.assertIn("Ran 2 tests", results["c5"])
        self.assertIn("Successfully replaced", results["c4"])
        previous = reopened.leaf_id
        script = "/tree\n12\n新分支 BETA\n/compact --keep 1\n压缩后继续\n/exit\n"
        out, _, requests, branched = self.invoke(work, "interactive", ["收到 BETA", SUMMARY, PREFIX, "继续 BETA"],
                                                 resume=True, script=script)
        self.assertIn("压缩完成", out)
        self.assertNotIn("ALPHA", str(requests[0]["messages"]))
        self.assertIn("ALPHA", str(branched.get_branch(previous)))
        self.assertNotIn("tools", requests[1])
        self.assertIn(SUMMARY, requests[-1]["messages"][1]["content"])
        self.assertIn("compaction", [r["type"] for r in branched.get_branch()])
        _, _, last, store = self.invoke(work, "print", ["继续成功"], "继续复核", resume=True)
        self.assertEqual(first.header["id"], store.header["id"])
        visible = last[0]["messages"]
        self.assertIn(SUMMARY, visible[1]["content"])
        self.assertIn("继续 BETA", visible[-2]["content"])
        self.assertNotIn("ALPHA", str(visible))
        self.assertNotIn("tool_call_id", str(visible))
