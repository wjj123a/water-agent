import asyncio
import os
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.core.app import create_session
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


class SessionBranchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "history.jsonl"
        self.requests = []
        self.replies = iter(["用 JSONL。", "每行一条。", "用 SQLite。", "是的。"])

    def new_store(self):
        return SessionStore.create(self.path, cwd=self.root)

    async def model(self, history):
        self.requests.append(deepcopy(history))
        return text("assistant", next(self.replies))

    async def test_live_session_can_extend_both_branches_without_repeating_history(self):
        session = AgentSession(self.model, {}, system_prompt="简答", store_factory=self.new_store)
        first = await session.prompt("怎么保存？")
        shared = session.leaf_id
        original = await session.prompt("继续讲")
        old_tip = session.leaf_id
        session.steer("旧分支引导")
        session.follow_up("旧分支后续")
        self.assertIsNone(session.branch(shared))
        self.assertEqual(session.messages, first)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(session.leaf_id, shared)
        alternative = await session.prompt("换个方案")
        alt_tip = session.leaf_id
        self.assertEqual(self.requests[-1], [*first, text("user", "换个方案")])
        self.assertEqual(alternative[-1], text("assistant", "用 SQLite。"))
        root, = session.get_tree()
        parent, = root["children"]
        self.assertEqual([child["children"][0]["entry"]["id"] for child in parent["children"]],
                         [old_tip, alt_tip])
        parent["children"].clear()
        self.assertEqual(len(session.get_tree()[0]["children"][0]["children"]), 2)

        session.branch(old_tip)
        self.assertEqual(session.messages, original)
        self.assertEqual(SessionStore.open(self.path).leaf_id, old_tip)
        final = await session.prompt("逐行读取吗？")
        self.assertEqual(self.requests[-1], [*original, text("user", "逐行读取吗？")])
        store = SessionStore.open(self.path)
        self.assertEqual(store.get_messages(), final[1:])
        self.assertEqual(store.get_branch()[-2]["parent_id"], old_tip)
        self.assertEqual([row["message"] for row in store.get_branch(alt_tip)], alternative[1:])
        self.assertEqual(len(self.path.read_bytes().splitlines()), 11)  # 文件头、8 条消息、2 次切换

    async def test_empty_memory_and_reset_do_not_create_or_reopen_files(self):
        for factory in (None, self.new_store):
            session = AgentSession(self.model, {}, store_factory=factory)
            self.assertEqual(session.get_tree(), [])
            self.assertIsNone(session.leaf_id)
            with self.assertRaises(RuntimeError):
                session.branch("missing")
            self.assertFalse(self.path.exists())
        await session.prompt("开始")
        old_tip = session.leaf_id
        before = self.path.read_bytes()
        session.reset()
        with self.assertRaises(RuntimeError):
            session.branch(old_tip)
        self.assertIsNone(session.leaf_id)
        self.assertEqual(session.get_tree(), [])
        self.assertEqual(self.path.read_bytes(), before)

    async def test_invalid_and_current_nodes_keep_queued_input_and_file_unchanged(self):
        session = AgentSession(self.model, {}, store_factory=self.new_store)
        history = await session.prompt("开始")
        before = self.path.read_bytes()
        session.steer("只看当前配置")
        with self.assertRaises(ValueError):
            session.branch("missing")
        session.branch(session.leaf_id)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(session.messages, history)
        await session.prompt("继续")
        self.assertEqual(self.requests[-1][-1], text("user", "只看当前配置"))

    async def test_busy_session_rejects_branch_until_cancelled(self):
        store = self.new_store()
        target = store.append_message(text("user", "第一问"))
        tip = store.append_message(text("assistant", "回答"))
        started = asyncio.Event()

        async def waiting(history):
            started.set()
            await asyncio.Event().wait()

        session = AgentSession(waiting, {}, initial_store=store)
        before = self.path.read_bytes()
        task = asyncio.create_task(session.prompt("等待"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            with self.assertRaises(RuntimeError):
                session.branch(target)
            self.assertEqual(session.leaf_id, tip)
            self.assertEqual(self.path.read_bytes(), before)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        session.branch(target)
        self.assertEqual(session.messages, [text("user", "第一问")])

    async def test_tool_history_is_reused_but_cannot_stop_mid_call(self):
        store = self.new_store()
        store.append_message(text("user", "读文件"))
        call_id = store.append_message({"role": "assistant", "content": [
            {"type": "tool_call", "id": "read-1", "name": "read", "arguments": {"path": "note.txt"}},
        ]})
        store.append_message({**text("tool_result", "蓝色"), "tool_name": "read",
                              "tool_call_id": "read-1", "is_error": False})
        target = store.append_message(text("assistant", "已读。"))
        history = store.get_messages()
        tip = store.append_message(text("user", "旧追问"))
        read = AsyncMock()
        session = AgentSession(self.model, {"read": read}, initial_store=store)
        before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "工具"):
            session.branch(call_id)
        self.assertEqual(session.leaf_id, tip)
        self.assertEqual(self.path.read_bytes(), before)
        session.branch(target)
        await session.prompt("什么颜色？")
        self.assertEqual(self.requests, [[*history, text("user", "什么颜色？")]])
        read.assert_not_awaited()

    async def test_image_capability_is_checked_before_persisting_switch(self):
        store = self.new_store()
        shared = store.append_message(text("user", "开始"))
        image = {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="}
        store.append_message({"role": "user", "content": [image]})
        target = store.append_message(text("assistant", "收到图片"))
        store.branch(shared)
        tip = store.append_message(text("assistant", "文本分支"))
        before = self.path.read_bytes()
        client = SimpleNamespace(close=AsyncMock())
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}):
            async with create_session(
                "small", client_factory=Mock(return_value=client), initial_store=store,
                model_inputs={"vision": ["text", "image"]},
            ) as session:
                with self.assertRaisesRegex(ValueError, "图片"):
                    session.branch(target)
                self.assertEqual(session.leaf_id, tip)
                self.assertEqual(self.path.read_bytes(), before)
                self.assertFalse(session.requires_images)
                session.set_model("vision")
                current = session.model
                session.branch(target)
                self.assertTrue(session.requires_images)
                self.assertIs(session.model, current)
                self.assertEqual(session.model_name, "vision")
                with self.assertRaisesRegex(ValueError, "图片"):
                    session.set_model("small")
                session.branch(tip)
                session.set_model("small")
        client.close.assert_awaited_once()

    async def test_failed_branch_write_does_not_replace_memory_or_drop_queues(self):
        store = self.new_store()
        session = AgentSession(self.model, {}, initial_store=store)
        await session.prompt("开始")
        target = session.leaf_id
        original = await session.prompt("继续讲")
        tip = session.leaf_id
        session.steer("保留引导")
        before = self.path.read_bytes()
        with patch.object(store, "_write_row", side_effect=OSError("磁盘已满")):
            with self.assertRaises(OSError):
                session.branch(target)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(session.leaf_id, tip)
        self.assertEqual(session.messages, original)
        await session.prompt("继续")
        self.assertEqual(self.requests[-1][-1], text("user", "保留引导"))

    async def test_unsaved_turn_is_flushed_before_switching_or_preserved_on_failure(self):
        store = self.new_store()
        session = AgentSession(self.model, {}, initial_store=store)
        first = await session.prompt("开始")
        target = session.leaf_id
        with patch.object(store, "append_message", side_effect=OSError("磁盘已满")):
            with self.assertRaises(OSError):
                await session.prompt("继续讲")
            unsaved = deepcopy(session.messages)
            with self.assertRaises(OSError):
                session.branch(target)
            self.assertEqual(session.messages, unsaved)
            self.assertEqual(store.get_messages(), first)
        session.branch(target)
        self.assertEqual(session.messages, first)
        self.assertEqual(len(self.requests), 2)
        reopened = SessionStore.open(self.path)
        self.assertEqual(reopened.get_messages(), first)
        child, = reopened.get_tree()[0]["children"][0]["children"]
        self.assertEqual(child["children"][0]["entry"]["message"], unsaved[-1])
