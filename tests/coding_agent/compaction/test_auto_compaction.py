import asyncio
import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock

from water_agent.coding_agent.compaction import ContextBudget, ContextBudgetExceeded, SummaryError
from water_agent.coding_agent.main import main
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def answer(value, usage=None):
    result = {**text("assistant", value), "stop_reason": "stop"}
    if usage is not None:
        result["usage"] = {"total_tokens": usage}
    return result


SUMMARY = "## 目标\n确认代号\n## 约束与偏好\n无\n## 进展\n已确认\n## 关键决策\n无\n## 下一步\n待命\n## 关键上下文\nABC"
PREFIX = "## 本轮请求\n读文件\n## 本轮进展\n无\n## 待处理\n读取文件"


class AutoCompactionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = SessionStore.create(self.root / "demo.jsonl", cwd=self.root)
        self.budget = ContextBudget(4096, 512, keep_recent_tokens=5)

    def seed(self, usage=3584):
        for msg in [text("user", "代号是 ABC"), answer("明白"), text("user", "请待命"), answer("好的", usage)]:
            self.store.append_message(msg)

    async def test_over_budget_rebuilds_before_request_and_saves_once(self):
        self.seed()
        events = []
        model = AsyncMock(side_effect=[answer(SUMMARY), answer("收到")])
        session = AgentSession(model, {}, initial_store=self.store, context_budget=self.budget)
        await session.prompt("继续", on_event=events.append, stream_text=False)
        summary, chat = model.await_args_list
        self.assertFalse(summary.kwargs["allow_tools"])
        self.assertNotIn("继续", str(summary.args))
        self.assertIn(SUMMARY, chat.args[0][0]["content"][0]["text"])
        self.assertEqual(chat.args[0][1:4], [text("user", "请待命"), answer("好的"), text("user", "继续")])
        self.assertEqual([e["type"] for e in events], [
            "agent_start", "auto_compaction_start", "auto_compaction_end", "turn_start", "message_start",
            "message_update", "message_end", "turn_end", "agent_end",
        ])
        restored = SessionStore.open_recent(self.root, cwd=self.root)
        self.assertEqual(len(restored.get_branch()), 7)
        self.assertEqual(AgentSession(model, {}, initial_store=restored).messages, session.messages)

    async def test_exact_budget_and_disabled_auto_compaction(self):
        self.seed(3582)
        model = AsyncMock(return_value=answer("好", 3584))
        session = AgentSession(model, {}, initial_store=self.store, context_budget=self.budget)
        await session.prompt("继续")
        session.context_budget = ContextBudget(4096, 512, auto_compact=False, keep_recent_tokens=5)
        with self.assertRaises(ContextBudgetExceeded):
            await session.prompt("再来")
        model.assert_awaited_once()
        self.assertEqual(len(self.store.get_branch()), 6)

    async def test_new_input_alone_exceeds_budget_without_request_or_write(self):
        self.seed()
        before = self.store.path.read_bytes()
        model = AsyncMock()
        session = AgentSession(model, {}, initial_store=self.store, context_budget=self.budget)
        with self.assertRaises(ContextBudgetExceeded):
            await session.prompt("长" * 4000)
        model.assert_not_awaited()
        self.assertEqual(self.store.path.read_bytes(), before)

    async def test_tool_result_and_steering_survive_without_replaying_tool(self):
        self.seed(20)
        call = {"role": "assistant", "stop_reason": "tool_use", "usage": {"total_tokens": 3584},
                "content": [{"type": "tool_call", "id": "r", "name": "read", "arguments": {}}]}
        async def read():
            session.steer("按原样返回")
            return [{"type": "text", "text": "x" * 40}]
        tool = AsyncMock(side_effect=read)
        model = AsyncMock(side_effect=[call, answer(SUMMARY), answer(PREFIX), answer("完成")])
        session = AgentSession(model, {"read": tool}, initial_store=self.store, context_budget=self.budget)
        await session.prompt("读文件")
        tool.assert_awaited_once()
        self.assertEqual(model.await_count, 4)
        self.assertNotIn("按原样返回", str(model.await_args_list[1:3]))
        self.assertEqual([m["role"] for m in session.messages], ["user", "assistant", "tool_result", "user", "assistant"])
        self.assertEqual(session.messages[3], text("user", "按原样返回"))
        rows = SessionStore.open(self.store.path).get_branch()
        self.assertEqual(rows[7]["first_kept_entry_id"], rows[5]["id"])
        self.assertEqual(len(rows), 10)

    async def test_follow_up_triggers_compaction_after_completed_response(self):
        self.seed(20)
        model = AsyncMock(side_effect=[answer("好的", 3584), answer(SUMMARY), answer("结束")])
        session = AgentSession(model, {}, initial_store=self.store, context_budget=self.budget)
        session.follow_up("下一问")
        await session.prompt("请待命")
        self.assertEqual(session.messages[-2], text("user", "下一问"))
        self.assertEqual(self.store.get_messages().count(text("user", "下一问")), 1)
        self.assertEqual(model.await_count, 3)

    async def test_failure_after_tool_keeps_completed_history(self):
        self.seed(20)
        call = {"role": "assistant", "stop_reason": "tool_use", "usage": {"total_tokens": 3584},
                "content": [{"type": "tool_call", "id": "r", "name": "read", "arguments": {}}]}
        model = AsyncMock(side_effect=[call, answer("坏摘要")])
        tool = AsyncMock(return_value=[{"type": "text", "text": "x" * 40}])
        session = AgentSession(model, {"read": tool}, initial_store=self.store, context_budget=self.budget)
        with self.assertRaises(SummaryError):
            await session.prompt("读文件")
        tool.assert_awaited_once()
        self.assertEqual(SessionStore.open(self.store.path).get_messages(), session.messages)
        self.assertEqual(session.messages[-1]["role"], "tool_result")

    async def test_cancel_or_oversized_summary_does_not_commit_or_retry(self):
        self.seed()
        before = self.store.path.read_bytes()
        for response, error in [(asyncio.CancelledError(), asyncio.CancelledError),
                                (answer(SUMMARY + "大" * 4000), ContextBudgetExceeded)]:
            with self.subTest(error=error):
                model = AsyncMock(side_effect=[response])
                session = AgentSession(model, {}, initial_store=self.store, context_budget=self.budget)
                with self.assertRaises(error):
                    await session.prompt("继续")
                model.assert_awaited_once()
                self.assertEqual(self.store.path.read_bytes(), before)
                self.assertEqual(session.messages, self.store.get_messages())

    def test_defaults_and_invalid_options(self):
        self.assertEqual(ContextBudget(4096, 512).auto_keep_tokens, 896)
        self.assertEqual(ContextBudget(128000).auto_keep_tokens, 20000)
        for args in (["--keep-recent-tokens", "0", "--context-window", "4096"],
                     ["--keep-recent-tokens", "100"]):
            factory = Mock()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--model", "demo", *args, "hi"], client_factory=factory)
            factory.assert_not_called()
