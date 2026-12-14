import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from water_agent.coding_agent.compaction import SummaryError, estimate_context_tokens
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore, build_session_context
from water_agent.coding_agent.session.tree import build_tree_rows


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def reply(value):
    return {**text("assistant", value), "stop_reason": "stop"}


HISTORY = "## 目标\n问候\n## 约束与偏好\n无\n## 进展\n已问候\n## 关键决策\n无\n## 下一步\n读文件\n## 关键上下文\na"
PREFIX = "## 本轮请求\n读文件\n## 本轮进展\n无\n## 待处理\n读取 a"


class CompactionStoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "demo.jsonl"
        self.store = SessionStore.create(self.path, cwd=self.root)
        self.messages = [
            text("user", "你好"), reply("你好"), text("user", "读文件"),
            {"role": "assistant", "stop_reason": "tool_use", "usage": {"total_tokens": 9000},
             "content": [{"type": "tool_call", "id": "r", "name": "read", "arguments": {"path": "a"}}]},
            {**text("tool_result", "abcdefgh"), "tool_call_id": "r", "tool_name": "read", "is_error": False},
        ]
        self.ids = [self.store.append_message(m) for m in self.messages]

    async def test_compact_resume_and_append_only_new_messages(self):
        before = self.path.read_bytes()
        model = AsyncMock(side_effect=[reply(HISTORY), reply(PREFIX)])
        session = AgentSession(model, {}, initial_store=self.store, system_prompt="规则")
        leaf = await session.compact(keep_recent_tokens=2)
        self.assertTrue(leaf)
        self.assertEqual(session.leaf_id, leaf)
        self.assertTrue(self.path.read_bytes().startswith(before))
        row = json.loads(self.path.read_bytes()[len(before):])
        self.assertEqual(row["type"], "compaction")
        self.assertEqual(row["parent_id"], self.ids[-1])
        self.assertEqual(row["first_kept_entry_id"], self.ids[3])
        self.assertEqual(row["tokens_before"], 9002)
        self.assertEqual(row["summary"], HISTORY + "\n\n---\n\n" + PREFIX)
        self.assertEqual(self.store.get_messages(), self.messages)
        self.assertEqual([m["role"] for m in session.messages], ["system", "user", "assistant", "tool_result"])
        self.assertIn(row["summary"], session.messages[1]["content"][0]["text"])
        self.assertIsNone(estimate_context_tokens(session.messages).last_usage_index)
        self.assertIsNone(await session.compact(keep_recent_tokens=1))
        self.assertEqual(model.await_count, 2)
        recent = SessionStore.open_recent(self.root, cwd=self.root)
        model = AsyncMock(return_value={**reply("已完成"), "usage": {"total_tokens": 75}})
        resumed = AgentSession(model, {}, initial_store=recent, system_prompt="规则")
        self.assertEqual(resumed.messages, session.messages)
        await resumed.prompt("继续")
        self.assertEqual(model.await_args.args[0][:4], session.messages)
        reopened = SessionStore.open(self.path)
        self.assertEqual(len(reopened.get_branch()), 8)
        self.assertEqual(reopened.get_branch()[-2]["parent_id"], leaf)
        self.assertEqual(estimate_context_tokens(build_session_context(reopened.get_branch()).to_messages()).tokens, 75)
        self.assertEqual(reopened.get_messages()[:5], self.messages)

    async def test_second_compaction_uses_retained_ids_and_previous_summary(self):
        self.store.append_compaction("旧摘要", self.ids[3], 9002)
        self.store.append_message(reply("已读取"))
        last = self.store.append_message(text("user", "继续"))
        model = AsyncMock(return_value=reply(HISTORY))
        session = AgentSession(model, {}, initial_store=self.store, system_prompt="规则")
        await session.compact(keep_recent_tokens=2)
        model.assert_awaited_once()
        request = json.loads(model.await_args.args[0][1]["content"][0]["text"])
        self.assertEqual(request["previous_summary"], "旧摘要")
        self.assertEqual([m["role"] for m in request["messages"]], ["assistant", "tool_result", "assistant"])
        reopened = SessionStore.open(self.path)
        self.assertEqual(reopened.get_branch()[-1]["first_kept_entry_id"], last)
        context = build_session_context(reopened.get_branch())
        self.assertEqual(context.summary, HISTORY)
        self.assertEqual([e["id"] for e in context.entries], [last])
        self.assertEqual(session.messages[1:], context.to_messages())

    async def test_branch_and_fork_use_only_ancestor_summaries(self):
        leaf = self.store.append_compaction("旧摘要", self.ids[3], 9002)
        later = self.store.append_message(text("user", "继续"))
        session = AgentSession(AsyncMock(), {}, initial_store=self.store)
        rows = dict(build_tree_rows(session.get_tree(), session.leaf_id))
        self.assertIn("压缩", rows[leaf])
        session.branch(self.ids[-1])
        self.assertEqual(session.messages, self.messages)
        session.branch(leaf)
        self.assertEqual(len(session.messages), 3)
        copied = session.fork(later)
        fork = SessionStore.open(copied)
        self.assertEqual(fork.leaf_id, leaf)
        self.assertEqual(build_session_context(fork.get_branch()).to_messages(), session.messages)
        self.assertEqual(fork.get_messages(), self.messages)
        self.assertEqual(SessionStore.open(session.fork(leaf)).get_messages(), self.messages)
        self.assertEqual(session.messages, self.messages)

    async def test_no_cut_does_not_request_or_write(self):
        model = AsyncMock()
        session = AgentSession(model, {}, initial_store=self.store)
        before = self.path.read_bytes()
        self.assertIsNone(await session.compact())
        self.assertEqual(self.path.read_bytes(), before)
        model.assert_not_awaited()

    async def test_failures_do_not_activate_or_save_summary(self):
        before = self.path.read_bytes()
        for error, responses in [(SummaryError, [reply("错误")]), (asyncio.CancelledError, [asyncio.CancelledError()]),
                                 (OSError, [reply(HISTORY), reply(PREFIX)])]:
            session = AgentSession(AsyncMock(side_effect=responses), {}, initial_store=self.store)
            with self.subTest(error=error), patch.object(self.store, "_write_row", side_effect=OSError()), self.assertRaises(error):
                await session.compact(keep_recent_tokens=2)
            self.assertEqual(session.messages, self.messages)
            self.assertEqual(session.leaf_id, self.ids[-1])
            self.assertEqual(self.path.read_bytes(), before)
            self.assertIsNone(await session.compact())

    def test_rejects_invalid_boundary_metadata_and_sibling(self):
        self.store.branch(self.ids[1])
        current = self.store.append_message(text("user", "新分支"))
        before = self.path.read_bytes()
        for args in [(" ", current, 1), ("摘要", current, True), ("摘要", current, -1),
                     ("摘要", self.ids[0], 1), ("摘要", self.ids[3], 2), ("摘要", "missing", 2)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.store.append_compaction(*args)
        self.assertEqual(self.path.read_bytes(), before)
        self.store.branch(self.ids[-1])
        with self.assertRaises(ValueError):
            self.store.append_compaction("摘要", self.ids[-1], 2)
        self.store.append_message(self.messages[3])
        with self.assertRaises(ValueError):
            self.store.append_compaction("摘要", self.ids[3], 2)

    def test_damaged_compaction_record_reports_line(self):
        self.store.append_compaction("摘要", self.ids[3], 9002)
        lines = self.path.read_bytes().splitlines(keepends=True)
        good = json.loads(lines[-1])
        for change in ({"summary": ""}, {"parent_id": None}, {"first_kept_entry_id": self.ids[-1]},
                       {"tokens_before": "0"}, {"first_kept_entry_id": "bad"}):
            self.path.write_bytes(b"".join(lines[:-1]) + json.dumps({**good, **change}).encode() + b"\n")
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "第 7 行"):
                SessionStore.open(self.path)
