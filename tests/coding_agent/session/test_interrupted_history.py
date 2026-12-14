import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent import create_agent
from water_agent.agent.messages import check_tool_pairs
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def call(call_id):
    return {"type": "tool_call", "id": call_id, "name": "write",
            "arguments": {"path": "sample.txt", "content": "done"}}


def batch(*ids):
    return {"role": "assistant", "stop_reason": "tool_use", "content": [call(i) for i in ids]}


def result(call_id):
    return {**text("tool_result", "真实回执"), "tool_call_id": call_id, "tool_name": "write", "is_error": False}


class InterruptedHistoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "interrupted.jsonl"
        self.store = SessionStore.create(self.path, cwd=self.root)
        self.store.append_message(text("user", "写文件"))

    async def test_partial_batch_preserves_real_results_and_recovers_missing_ids_once(self):
        self.store.append_message(batch("a", "b", "c", "d"))
        self.store.append_message(result("d"))
        self.store.append_message(result("b"))
        before = self.path.read_bytes()
        raw = self.store.get_messages()
        write = AsyncMock()
        model = AsyncMock(return_value=text("assistant", "待核实"))
        restored = SessionStore.open(self.path)
        session = AgentSession(model, {"write": write}, initial_store=restored, system_prompt="简答")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(restored.get_messages(), raw)
        self.assertEqual(session.messages[1:5], raw)
        extra = session.messages[5:]
        self.assertEqual([m["tool_call_id"] for m in extra], ["a", "c"])
        for item in extra:
            self.assertEqual(item["tool_name"], "write")
            self.assertTrue(item["is_error"] and item["is_synthetic"])
            self.assertIn("执行结果未知", item["content"][0]["text"])
        check_tool_pairs(session.messages)

        await session.prompt("继续")
        check_tool_pairs(model.await_args.args[0])
        self.assertTrue(self.path.read_bytes().startswith(before))
        self.assertEqual(SessionStore.open(self.path).get_messages(), session.messages[1:])
        again = AgentSession(model, {"write": write}, initial_store=SessionStore.open(self.path))
        self.assertEqual(again.messages, session.messages[1:])
        write.assert_not_awaited()

    async def test_failed_recovery_append_can_resume_without_duplicate_or_model_request(self):
        self.store.append_message(batch("a", "b"))
        model = AsyncMock(return_value=text("assistant", "已核实"))
        session = AgentSession(model, {}, initial_store=self.store)
        append = self.store.append_message

        def fail_second(message):
            if message.get("tool_call_id") == "b":
                raise OSError("磁盘已满")
            return append(message)

        with patch.object(self.store, "append_message", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "磁盘已满"):
                await session.prompt("不应提交")
        model.assert_not_awaited()
        self.assertEqual(SessionStore.open(self.path).get_messages()[-1]["tool_call_id"], "a")
        await session.prompt("继续")
        messages = SessionStore.open(self.path).get_messages()
        self.assertEqual([m["tool_call_id"] for m in messages if m["role"] == "tool_result"], ["a", "b"])
        self.assertNotIn("不应提交", str(messages))
        check_tool_pairs(messages)

    async def test_sdk_resume_after_compaction_preserves_summary_and_paired_tool(self):
        kept = self.store.append_message(text("user", "第二轮"))
        self.store.append_message(text("assistant", "收到"))
        self.store.append_compaction("原摘要", kept, 200)
        self.store.append_message(text("user", "请写入"))
        self.store.append_message(batch("w1"))
        original = self.path.read_bytes()
        reply = SimpleNamespace(content="请核实", tool_calls=[])
        create = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=reply, finish_reason="stop")]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake"}), patch.object(Path, "home", return_value=self.root):
            async with create_agent("test", cwd=self.root, resume=self.path, client_factory=Mock(return_value=client),
                                    enabled_tools=["write"]) as agent:
                self.assertEqual(self.path.read_bytes(), original)
                check_tool_pairs(agent.messages)
                await agent.prompt("继续", stream=False)
        sent = create.await_args.kwargs["messages"]
        self.assertIn("原摘要", sent[0]["content"])
        self.assertEqual(sent[-2]["tool_call_id"], "w1")
        self.assertIn("执行结果未知", sent[-2]["content"])
        self.assertFalse((self.root / "sample.txt").exists())
        self.assertTrue(self.path.read_bytes().startswith(original))
        self.assertEqual(len(SessionStore.open(self.path).get_messages()), 8)

    async def test_direct_session_rejects_corrupt_history_and_cuts_remain_strict(self):
        target = self.store.append_message(batch("a", "b"))
        self.store.append_message(result("a"))
        after = self.store.append_message(text("user", "中间断开"))
        original = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "第 4 条消息"):
            AgentSession(AsyncMock(), {}, initial_store=SessionStore.open(self.path))
        with self.assertRaisesRegex(ValueError, "工具"):
            self.store.branch(target)
        with self.assertRaisesRegex(ValueError, "工具"):
            self.store.fork(after)
        self.assertEqual(self.path.read_bytes(), original)

    async def test_duplicate_call_id_is_not_an_interrupted_tail(self):
        self.store.append_message(batch("same", "other"))
        rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
        rows[-1]["message"] = batch("same", "same")
        damaged = b"".join((json.dumps(row) + "\n").encode() for row in rows)
        self.path.write_bytes(damaged)
        with self.assertRaisesRegex(ValueError, "第 3 行.*重复"):
            SessionStore.open(self.path)
        self.assertEqual(self.path.read_bytes(), damaged)
