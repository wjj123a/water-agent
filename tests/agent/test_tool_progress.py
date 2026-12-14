import asyncio
import io
import json
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from unittest.mock import AsyncMock, Mock

from water_agent import Agent, ExtensionAPI, report_tool_progress
from water_agent.agent.loop import run_agent
from water_agent.agent.tools.progress import tool_progress
from water_agent.coding_agent.modes.interactive import run_interactive
from water_agent.coding_agent.modes.json_mode import run_json_mode
from water_agent.coding_agent.modes.print_mode import run_print_mode
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore
from water_agent.coding_agent.tools.shell.runner import _read_stream, run_shell


def blocks(value):
    return [{"type": "text", "text": value}]


def batch(*ids):
    return {"role": "assistant", "stop_reason": "tool_use", "content": [
        {"type": "tool_call", "id": i, "name": "scan", "arguments": {"path": i}} for i in ids
    ]}


FINAL = {"role": "assistant", "stop_reason": "stop", "content": blocks("完成")}


def updates(events):
    return [e for e in events if e["type"] == "tool_execution_update"]


class ToolProgressTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "history.jsonl"

    async def test_parallel_progress_is_live_and_only_final_results_are_persisted(self):
        events = []
        first, second = asyncio.Event(), asyncio.Event()

        async def scan(path):
            if path == "a":
                report_tool_progress("进度 A1")
                first.set()
                await second.wait()
                report_tool_progress("进度 A2")
            else:
                await first.wait()
                report_tool_progress("进度 B1")
                second.set()
            return blocks("结果 " + path)

        requests = []

        async def model(messages):
            requests.append(messages.copy())
            return batch("a", "b") if len(requests) == 1 else FINAL
        session = AgentSession(model, {"scan": scan}, tool_execution="parallel",
                               initial_store=SessionStore.create(self.path, cwd=self.root))
        async with asyncio.timeout(3):
            history = await session.prompt("检查", on_event=events.append, stream_text=False)
        self.assertEqual(updates(events), [
            {"type": "tool_execution_update", "tool_call_id": i, "tool_name": "scan",
             "partial_result": blocks("进度 " + label)}
            for i, label in [("a", "A1"), ("b", "B1"), ("a", "A2")]
        ])
        self.assertEqual([e["tool_call_id"] for e in events if e["type"] == "tool_execution_end"], ["b", "a"])
        self.assertEqual([m["content"] for m in history[2:4]], [blocks("结果 a"), blocks("结果 b")])
        self.assertEqual(requests, [history[:1], history[:-1]])
        self.assertEqual(len(history), 5)
        self.assertNotIn("进度", self.path.read_text(encoding="utf-8"))
        restored = AgentSession(AsyncMock(return_value=FINAL), {}, initial_store=SessionStore.open(self.path))
        self.assertEqual(restored.messages, history)
        after = []
        await restored.prompt("继续", on_event=after.append)
        self.assertFalse(updates(after))

    async def test_cancellation_stops_late_updates_from_inherited_context(self):
        started, release = asyncio.Event(), asyncio.Event()
        events, children = [], []

        async def later():
            await release.wait()
            report_tool_progress("迟到")

        async def scan(path):
            children.append(asyncio.create_task(later()))
            report_tool_progress("开始")
            started.set()
            await asyncio.Event().wait()

        model = AsyncMock(return_value=batch("a"))
        session = AgentSession(model, {"scan": scan})
        task = asyncio.create_task(session.prompt("检查", on_event=events.append))
        try:
            await asyncio.wait_for(started.wait(), 2)
            self.assertEqual(updates(events)[0]["partial_result"], blocks("开始"))
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            release.set()
            await asyncio.gather(*children)
        self.assertEqual(len(updates(events)), 1)
        end, = [e for e in events if e["type"] == "tool_execution_end"]
        self.assertTrue(end["cancelled"])
        self.assertEqual(session.messages, [])
        model.assert_awaited_once()

    async def test_broken_sdk_listener_cannot_change_other_listeners_or_final_result(self):
        received, observed = [], []
        api = ExtensionAPI(self.root)
        api.on("tool_execution_update", observed.append)

        async def scan(path):
            report_tool_progress("扫描中")
            return blocks("完成一次")

        def broken(event):
            if event["type"].startswith("tool_execution_"):
                event.clear()
                raise RuntimeError("内部诊断")

        session = AgentSession(AsyncMock(side_effect=[batch("a"), FINAL]), {"scan": scan}, extensions=api,
                               initial_store=SessionStore.create(self.path, cwd=self.root))
        sdk = Agent(session, ("text",))
        sdk.subscribe(broken)
        sdk.subscribe(received.append)
        with redirect_stderr(io.StringIO()) as errors:
            result = await sdk.prompt("检查", stream=False)
        self.assertTrue(result.ok)
        self.assertEqual(updates(received), observed)
        self.assertEqual(len(observed), 1)
        self.assertIn("tool_execution_update", errors.getvalue())
        self.assertNotIn("内部诊断", errors.getvalue())
        saved = SessionStore.open(self.path).get_messages()
        self.assertEqual(len(saved), 4)
        self.assertEqual(saved[2]["content"], blocks("完成一次"))
        self.assertFalse(saved[2]["is_error"])

    async def test_direct_observer_failure_does_not_replace_tool_error_or_block_save(self):
        def broken(event):
            if event["type"] in ("tool_execution_update", "tool_execution_end"):
                raise ValueError("监听器失败")

        async def scan(path):
            report_tool_progress("已开始")
            raise OSError("读取失败")

        session = AgentSession(AsyncMock(side_effect=[batch("a"), FINAL]), {"scan": scan},
                               initial_store=SessionStore.create(self.path, cwd=self.root))
        with redirect_stderr(io.StringIO()) as errors:
            await session.prompt("检查", on_event=broken)
        self.assertIn("tool_execution_update", errors.getvalue())
        self.assertIn("tool_execution_end", errors.getvalue())
        saved = SessionStore.open(self.path).get_messages()
        self.assertTrue(saved[2]["is_error"])
        self.assertIn("读取失败", saved[2]["content"][0]["text"])

    async def test_shell_progress_precedes_exit_and_does_not_include_output(self):
        lines = []
        release = self.root / "release"

        async def scan(path):
            script = (
                "import pathlib,sys,time\n"
                "sys.stdout.write('private-out')\nsys.stdout.flush()\n"
                "while not pathlib.Path('release').exists(): time.sleep(0.01)\n"
                "sys.stderr.write('private-err')\n"
            )
            return await run_shell([sys.executable, "-c", script], cwd=self.root, timeout=5)

        def receive(line):
            event = json.loads(line)
            lines.append(event)
            if event["type"] == "tool_execution_update":
                release.touch()

        model = AsyncMock(side_effect=[batch("a"), FINAL])
        session = AgentSession(model, {"scan": scan})
        await run_json_mode(lambda on_event: session.prompt("运行", on_event=on_event, stream_text=False),
                            session_header={"type": "session"}, write=receive)
        self.assertEqual([e["partial_result"] for e in updates(lines)],
                         [blocks("stdout 已接收 11 字节"), blocks("stderr 已接收 11 字节")])
        self.assertNotIn("private-", str(lines))
        self.assertFalse(session.messages[2]["is_error"])
        self.assertIn("private-out", session.messages[2]["content"][0]["text"])

    async def test_progress_counts_bytes_across_split_utf8_and_delivers_last_count(self):
        data = "你好".encode()
        stream = Mock(read=AsyncMock(side_effect=[data[:1], data[1:3], data[3:], b""]))
        reports = []
        with tool_progress(reports.append):
            result = await _read_stream(stream)
        self.assertEqual(result.text, "你好")
        self.assertEqual(reports[0], "stdout 已接收 1 字节")
        self.assertEqual(reports[-1], "stdout 已接收 6 字节")
        self.assertEqual(reports.count(reports[-1]), 1)

    async def test_interactive_displays_a_single_progress_line_and_no_final_tool_body(self):
        async def scan(path):
            report_tool_progress("已读取 20 个文件")
            return blocks("私有正文")

        outputs = []
        session = AgentSession(AsyncMock(side_effect=[batch("a"), FINAL]), {"scan": scan})
        await run_interactive(session, read_line=Mock(side_effect=["检查", "/exit"]), write_line=outputs.append)
        self.assertEqual(outputs, ["[执行中] scan", "[进度] scan (a) 已读取 20 个文件", "[已完成] scan", "Agent：完成"])

    async def test_no_listener_and_model_argument_named_on_update(self):
        report_tool_progress("调用范围外")
        call = batch("a")
        call["content"][0]["arguments"]["on_update"] = "业务参数"

        async def scan(path, on_update):
            report_tool_progress("没有订阅者")
            return blocks(on_update)

        history = await run_agent([], AsyncMock(side_effect=[call, FINAL]), {"scan": scan})
        self.assertEqual(history[1]["content"], blocks("业务参数"))

    async def test_worker_update_runs_on_event_loop_before_final_result(self):
        observed = []

        async def scan(path):
            await asyncio.to_thread(report_tool_progress, "工作线程上报")
            return blocks("最终结果")

        def observe(event):
            if event["type"].startswith("tool_execution_"):
                observed.append((get_ident(), event["type"]))

        await run_agent([], AsyncMock(side_effect=[batch("a"), FINAL]), {"scan": scan}, on_event=observe)
        self.assertEqual(observed, [(get_ident(), "tool_execution_" + kind) for kind in ("start", "update", "end")])

    async def test_streaming_print_mode_ignores_progress(self):
        async def scan(path):
            report_tool_progress("进度")
            return blocks("结果")

        async def model(history, *, on_text_delta):
            if history[-1]["role"] == "user":
                return batch("a")
            on_text_delta("完成")
            return FINAL

        out = []
        session = AgentSession(model, {"scan": scan})
        code = await run_print_mode(lambda on_event: session.prompt("检查", on_event=on_event),
                                    stream=True, write=out.append)
        self.assertEqual((code, "".join(out)), (0, "完成\n"))
