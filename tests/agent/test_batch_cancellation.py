import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from water_agent.agent.loop import run_agent
from water_agent.agent.messages import check_tool_pairs
from water_agent.ai.providers.openai_chat import encode_message
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore
from water_agent.coding_agent.tools.write import create_write_tool


def batch(*names):
    return {"role": "assistant", "stop_reason": "tool_use", "content": [
        {"type": "tool_call", "id": name, "name": name, "arguments": {}} for name in names
    ]}


ANSWER = {"role": "assistant", "stop_reason": "stop", "content": [{"type": "text", "text": "完成"}]}


class BatchCancellationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "session.jsonl"

    async def cancel_after(self, coroutine, ready):
        task = asyncio.create_task(coroutine)
        try:
            await asyncio.wait_for(ready.wait(), timeout=3)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3)

    def assert_interrupted(self, result, status):
        self.assertTrue(result["is_error"])
        self.assertTrue(result["is_synthetic"])
        self.assertEqual(result["status"], status)
        wire = encode_message(result)
        self.assertEqual(wire["role"], "tool")
        self.assertEqual(wire["tool_call_id"], result["tool_call_id"])
        self.assertIn("结果未知" if status == "unknown" else "已跳过", wire["content"])

    async def test_serial_write_survives_cancellation_without_starting_the_last_tool(self):
        reply = batch("write", "edit", "read")
        reply["content"][0]["arguments"] = {"path": "a.txt", "content": "A"}
        write = AsyncMock(wraps=create_write_tool(self.root))
        ready, events = asyncio.Event(), []

        async def edit():
            (self.root / "b.txt").write_text("B", encoding="utf-8")
            ready.set()
            await asyncio.Event().wait()

        read = AsyncMock()
        model = AsyncMock(return_value=reply)
        tools = {"write": write, "edit": edit, "read": read}
        session = AgentSession(model, tools, store_factory=lambda: SessionStore.create(self.path, cwd=self.root))
        await self.cancel_after(session.prompt("执行", on_event=events.append), ready)
        model.assert_awaited_once()
        self.assertEqual((self.root / "a.txt").read_bytes(), b"A")
        self.assertEqual((self.root / "b.txt").read_bytes(), b"B")
        self.assertEqual([e["tool_call_id"] for e in events if e["type"] == "tool_execution_start"],
                         ["write", "edit"])
        saved = SessionStore.open(self.path).get_messages()
        self.assertEqual(session.messages, saved)
        check_tool_pairs(saved)
        self.assertEqual([r["tool_call_id"] for r in saved[2:]], ["write", "edit", "read"])
        self.assertFalse(saved[2]["is_error"])
        self.assertIn("a.txt", saved[2]["content"][0]["text"])
        self.assert_interrupted(saved[3], "unknown")
        self.assert_interrupted(saved[4], "skipped")
        resume = AsyncMock(return_value=ANSWER)
        restored = AgentSession(resume, tools, initial_store=SessionStore.open(self.path))
        await restored.prompt("核实进度")
        self.assertEqual(resume.await_args.args[0][:5], saved)
        self.assertEqual(len(SessionStore.open(self.path).get_messages()), 7)
        write.assert_awaited_once()
        read.assert_not_awaited()

    async def test_parallel_keeps_completed_success_and_failure_in_request_order_after_restart(self):
        last_done, ready = asyncio.Event(), asyncio.Event()

        async def first():
            await last_done.wait()
            session.steer("取消时丢弃")
            ready.set()
            return [{"type": "text", "text": "已完成"}]

        async def middle():
            await asyncio.Event().wait()

        async def last():
            last_done.set()
            raise ValueError("读取失败")

        model = AsyncMock(side_effect=[batch("first", "middle", "last"), ANSWER])
        session = AgentSession(model, {"first": first, "middle": middle, "last": last},
                               tool_execution="parallel", initial_store=SessionStore.create(self.path, cwd=self.root))
        await self.cancel_after(session.prompt("执行"), ready)
        model.assert_awaited_once()
        restored = AgentSession(AsyncMock(return_value=ANSWER), {}, initial_store=SessionStore.open(self.path))
        self.assertEqual(restored.messages, session.messages)
        self.assertEqual([r["tool_call_id"] for r in restored.messages[2:]], ["first", "middle", "last"])
        first_result, unknown, last_result = restored.messages[2:]
        self.assertEqual(first_result["content"][0]["text"], "已完成")
        self.assert_interrupted(unknown, "unknown")
        self.assertTrue(last_result["is_error"])
        self.assertIn("读取失败", last_result["content"][0]["text"])
        self.assertNotIn("is_synthetic", last_result)
        await session.prompt("继续")
        self.assertEqual(model.await_args.args[0][:5], restored.messages)
        self.assertEqual(model.await_args.args[0][5]["content"][0]["text"], "继续")
        self.assertEqual(model.await_count, 2)

    async def test_cancelled_parallel_child_stops_siblings_before_single_checkpoint(self):
        started, stopped = asyncio.Event(), asyncio.Event()
        snapshots = []

        async def wait():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async def cancel():
            await started.wait()
            raise asyncio.CancelledError()

        def checkpoint(history):
            self.assertTrue(stopped.is_set())
            snapshots.append(history)

        tools = {"wait": wait, "done": AsyncMock(return_value=[]), "cancel": cancel}
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(run_agent([], AsyncMock(return_value=batch(*tools)), tools,
                                             tool_execution="parallel", on_tool_batch_completed=checkpoint), 3)
        self.assertTrue(stopped.is_set())
        snapshot, = snapshots
        self.assert_interrupted(snapshot[1], "unknown")
        self.assertFalse(snapshot[2]["is_error"])
        self.assert_interrupted(snapshot[3], "unknown")

    async def test_no_completed_result_does_not_create_a_session(self):
        for mode in ("sequential", "parallel"):
            with self.subTest(mode=mode):
                session = AgentSession(AsyncMock(return_value=batch("wait")),
                                       {"wait": AsyncMock(side_effect=asyncio.CancelledError())},
                                       tool_execution=mode,
                                       store_factory=lambda: SessionStore.create(self.path, cwd=self.root))
                with self.assertRaises(asyncio.CancelledError):
                    await session.prompt("等待")
                self.assertEqual(session.messages, [])
                self.assertFalse(self.path.exists())

    async def test_parent_cancel_does_not_interrupt_sibling_cleanup_twice(self):
        ready, cleaned = asyncio.Event(), asyncio.Event()

        async def slow():
            ready.set()
            try:
                await asyncio.Event().wait()
            finally:
                # 另一工具立即退出，让 gather 先把取消交回批次执行器。
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                cleaned.set()

        session = AgentSession(AsyncMock(return_value=batch("done", "fast", "slow")), {
            "done": AsyncMock(return_value=[]), "fast": asyncio.Event().wait, "slow": slow,
        }, tool_execution="parallel")
        await self.cancel_after(session.prompt("执行"), ready)
        self.assertTrue(cleaned.is_set())
        self.assertEqual(len(session.messages), 5)
        for result in session.messages[3:]:
            self.assert_interrupted(result, "unknown")

    async def test_partial_save_can_be_retried_without_executing_tools_again(self):
        store = SessionStore.create(self.path, cwd=self.root)
        model = AsyncMock(side_effect=[batch("done", "cancel"), ANSWER])
        done = AsyncMock(return_value=[{"type": "text", "text": "修改完成"}])
        session = AgentSession(model, {"done": done, "cancel": AsyncMock(side_effect=asyncio.CancelledError())},
                               initial_store=store)
        append = store.append_message

        def fail_on_unknown(message):
            if message.get("status") == "unknown":
                raise OSError("磁盘已满")
            return append(message)

        with patch.object(store, "append_message", side_effect=fail_on_unknown):
            with self.assertRaisesRegex(OSError, "磁盘已满"):
                await session.prompt("执行")
        self.assertEqual(store.get_messages(), session.messages[:3])
        self.assert_interrupted(session.messages[3], "unknown")
        await session.prompt("进度")
        self.assertEqual(len(store.get_messages()), 6)
        check_tool_pairs(store.get_messages())
        done.assert_awaited_once()
