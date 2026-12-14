"""同一测试扩展通过 CLI -e 与 SDK 注册，记录终端未直接展示的公共事件。"""

import asyncio
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from water_agent import ExtensionAPI, create_agent, report_tool_progress
from water_agent.coding_agent.main import main
from water_agent.coding_agent.session.store import SessionStore

QUESTION = "检查颜色"
USAGE = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
PUBLIC = ("agent_start", "agent_end", "turn_start", "turn_end", "message_start", "message_update",
          "text_delta", "message_end", "tool_execution_start", "tool_execution_update", "tool_execution_end")


def register(api: ExtensionAPI) -> None:
    events = []
    for name in PUBLIC:
        api.on(name, events.append)
    api.on_close(lambda: (api.cwd / "events.json").write_text(json.dumps(events), encoding="utf-8"))

    async def scan():
        report_tool_progress("扫描中")
        if scenario == "tool_error":
            raise ValueError("私有回执")
        return [{"type": "text", "text": "私有回执"}]

    scenario = ""

    def provider(name, definitions):
        nonlocal scenario
        scenario = name

        async def model(messages, *, on_text_delta=None):
            if messages[-1]["role"] == "user":
                return {"role": "assistant", "stop_reason": "tool_use", "content": [
                    {"type": "tool_call", "id": "s1", "name": "scan", "arguments": {}},
                ]}
            result = messages[-1]
            if result["tool_call_id"] != "s1" or "私有回执" not in result["content"][0]["text"]:
                raise AssertionError("未收到配对回执")
            reason = "stop" if name in ("normal", "fallback", "tool_error") else name
            text = "蓝色" if reason == "stop" else "片段" if reason in ("length", "error") else ""
            if on_text_delta is not None and name != "fallback":
                for char in text:
                    on_text_delta(char)
            reply = {"role": "assistant", "stop_reason": reason, "usage": USAGE,
                     "content": [{"type": "text", "text": text}] if text else []}
            if reason in ("error", "aborted"):
                reply["error_message"] = "请求中断"
            return reply

        return model

    api.register_tool({"name": "scan", "parameters": {"type": "object", "properties": {}}}, scan)
    api.register_provider("fixture", provider)


class EntryEventTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(Path, "home", return_value=self.root / "home"))

    def invoke(self, mode, scenario, stream):
        work = self.root / scenario / str(stream) / mode
        work.mkdir(parents=True)
        sessions = work / "logs"
        model = "fixture::" + scenario
        client = Mock(side_effect=AssertionError("不应创建网络客户端"))
        public = []
        out, err = io.StringIO(), io.StringIO()

        async def run_sdk():
            async with create_agent(model, cwd=work, session_dir=sessions, enabled_tools=["scan"],
                                    client_factory=client, extensions=[register]) as agent:
                agent.subscribe(public.append)
                return await agent.prompt(QUESTION, stream=stream)

        with redirect_stdout(out), redirect_stderr(err):
            if mode == "sdk":
                result = asyncio.run(run_sdk())
                self.assertEqual(result.end_event(), public[-1])
                self.assertEqual(out.getvalue() + err.getvalue(), "")
                diagnostic = result.error or ""
            else:
                args = ["--model", model, "--cwd", str(work), "--session-dir", str(sessions), "--approve",
                        "--tools", "scan", "-e", str(Path(__file__).resolve()), "--stream" if stream else "--no-stream"]
                lines = ""
                if mode == "interactive":
                    args.append("--interactive")
                    lines = QUESTION + "\n/exit\n"
                elif mode == "rpc":
                    args.extend(["--mode", "rpc"])
                    lines = json.dumps({"type": "prompt", "id": "q1", "message": QUESTION}) + "\n"
                elif mode == "json":
                    args.extend(["--mode", "json", QUESTION])
                else:
                    args.extend(["--print", QUESTION])
                source = work / "input.txt"
                source.write_text(lines, encoding="utf-8")
                with source.open(encoding="utf-8") as stdin, patch.object(sys, "stdin", stdin):
                    code = main(args, client_factory=client)
                failed = scenario in ("length", "error", "aborted", "content_filter")
                self.assertEqual(code, int(failed and mode in ("json", "print")), err.getvalue())
                diagnostic = out.getvalue() if mode == "interactive" else err.getvalue()

        client.assert_not_called()
        trace = json.loads((work / "events.json").read_text(encoding="utf-8"))
        path, = sessions.glob("*.jsonl")
        store = SessionStore.open(path)
        output = out.getvalue()
        if mode in ("json", "rpc"):
            rows = [json.loads(line) for line in output.splitlines()]
            if mode == "json":
                self.assertEqual(rows[0], store.header)
                public = rows[1:]
            else:
                self.assertEqual(rows[0], {"type": "response", "id": "q1", "command": "prompt",
                                           "success": True, "data": {"disposition": "started"}})
                self.assertEqual(rows[-1], {"type": "agent_settled", "aborted": scenario == "aborted"})
                public = rows[1:-1]
        if mode in ("json", "rpc", "sdk"):
            self.assertEqual(public, trace)
        self.assertNotIn("私有回执", output + str(trace))
        self.assertNotIn("请求中断", str(trace))
        return trace, store.get_messages(), output, diagnostic

    def check_modes(self, scenario, stream, *, text="蓝色", diagnostic=""):
        reference = None
        for mode in ("sdk", "interactive", "print", "json", "rpc"):
            with self.subTest(mode=mode, scenario=scenario, stream=stream):
                events, saved, output, errors = self.invoke(mode, scenario, stream)
                if reference is None:
                    reference = events, saved
                self.assertEqual((events, saved), reference)
                self.assertEqual([m["role"] for m in saved], ["user", "assistant", "tool_result", "assistant"])
                self.assertEqual(saved[2]["is_error"], scenario == "tool_error")
                reason = scenario if diagnostic else "stop"
                self.assertEqual(events[-1], {"type": "agent_end", "ok": not diagnostic, "text": text,
                                              "stop_reason": reason, "usage": USAGE})
                fragments = ([text] if scenario == "fallback" else list(text)) if stream else []
                updates = ["text_delta", "message_update"] * len(fragments)
                if not stream and text:
                    updates = ["message_update"]
                self.assertEqual([e["type"] for e in events], [
                    "agent_start", "turn_start", "message_start", "message_update", "message_end",
                    "tool_execution_start", "tool_execution_update", "tool_execution_end", "turn_end",
                    "turn_start", "message_start", *updates, "message_end", "turn_end", "agent_end",
                ])
                self.assertEqual([e["turn"] for e in events if e["type"] == "turn_end"], [1, 2])
                self.assertEqual([e["stop_reason"] for e in events if e["type"] == "message_end"], ["tool_use", reason])
                self.assertEqual([e["stop_reason"] for e in events if e["type"] == "turn_end"], ["tool_use", reason])
                update, = [e for e in events if e["type"] == "tool_execution_update"]
                self.assertEqual(update["tool_call_id"], "s1")
                self.assertEqual(update["partial_result"], [{"type": "text", "text": "扫描中"}])
                self.assertEqual([e["delta"] for e in events if e["type"] == "text_delta"], fragments)
                if mode == "interactive":
                    self.assertEqual(output.count("[执行中] scan"), 1)
                    self.assertEqual(output.count("[进度] scan (s1) 扫描中"), 1)
                    self.assertEqual(output.count("[失败] scan" if scenario == "tool_error" else "[已完成] scan"), 1)
                    self.assertEqual(output.count("Agent："), int(bool(text)))
                    if text:
                        self.assertEqual(output.count("Agent：" + text), 1)
                if mode == "print":
                    self.assertEqual(output, text + "\n" if text else "")
                if diagnostic:
                    self.assertEqual(errors.count(diagnostic), 1)
                elif mode != "interactive":
                    self.assertEqual(errors, "")

    def test_streaming_and_nonstreaming_success(self):
        for stream in (True, False):
            self.check_modes("normal", stream)

    def test_stream_requested_but_provider_only_returns_final_text(self):
        self.check_modes("fallback", True)

    def test_tool_error_is_reported_once_and_model_can_continue(self):
        self.check_modes("tool_error", True)

    def test_interrupted_stream_and_aborted_reply(self):
        self.check_modes("error", True, text="片段", diagnostic="请求中断")
        self.check_modes("aborted", False, text="", diagnostic="请求中断")

    def test_output_limit_and_content_filter(self):
        self.check_modes("length", False, text="片段", diagnostic="已截断")
        self.check_modes("content_filter", False, text="", diagnostic="内容过滤器")
