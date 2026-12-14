import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

from water_agent.ai.providers.openai_chat import OpenAIChatModel, build_model_error
from water_agent.coding_agent.compaction import ContextBudget, SummaryError, is_context_overflow
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def answer(value):
    return {**text("assistant", value), "stop_reason": "stop"}


OVERFLOW = {"role": "assistant", "content": [], "stop_reason": "error",
            "error_code": "context_length_exceeded", "error_message": "provider diagnostics"}
SUMMARY = "## 目标\n确认代号\n## 约束与偏好\n无\n## 进展\n已确认\n## 关键决策\n无\n## 下一步\n待命\n## 关键上下文\nABC"
PREFIX = "## 本轮请求\n读文件\n## 本轮进展\n无\n## 待处理\n读取文件"


class OverflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "demo.jsonl"
        self.store = SessionStore.create(self.path, cwd=directory.name)
        for msg in (text("user", "代号为 ABC"), answer("明白"), text("user", "请待命"), answer("好的")):
            self.store.append_message(msg)
        self.budget = ContextBudget(4096, 512, keep_recent_tokens=5)

    def session(self, model):
        return AgentSession(model, {}, initial_store=self.store, context_budget=self.budget)

    def test_detects_explicit_errors_only(self):
        for value in ("This model's maximum context length is 4096 tokens. However, you requested 5000 tokens.",
                      "Your input exceeds the context window of this model.", "context_length_exceeded",
                      "Prompt is too long: 6000 tokens > 4096 maximum", "输入长度超过模型最大上下文长度"):
            with self.subTest(value=value):
                self.assertTrue(is_context_overflow(build_model_error(ValueError(value))))
        for value in ("rate limit exceeded", "connection refused", "max_tokens must be positive",
                      "output length exceeded", "context deadline exceeded", "413 Request Too Large"):
            with self.subTest(value=value):
                self.assertFalse(is_context_overflow(build_model_error(ValueError(value))))
        for reason in ("stop", "length", "aborted"):
            self.assertFalse(is_context_overflow({**OVERFLOW, "stop_reason": reason}))

    async def test_provider_body_recovery_retries_once_without_saving_failed_attempt(self):
        error = ValueError("diagnostics")
        error.body = {"error": {"code": "context_length_exceeded"}}

        def response(value):
            message = SimpleNamespace(content=value, tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

        create = AsyncMock(side_effect=[error, response(SUMMARY), response("成功")])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        session = self.session(OpenAIChatModel(client, "demo", tool_definitions=[{"name": "read"}]))
        events = []
        history = await session.prompt("继续", on_event=events.append, stream_text=False)
        first, summary, retry = [call.kwargs for call in create.await_args_list]
        self.assertEqual(first["tools"], retry["tools"])
        self.assertNotIn("tools", summary)
        self.assertNotIn("继续", str(summary))
        self.assertIn(SUMMARY, retry["messages"][0]["content"])
        self.assertEqual(retry["messages"][-1], {"role": "user", "content": "继续"})
        self.assertEqual(history[-1], answer("成功"))
        self.assertEqual([e for e in events if e["type"] == "message_end"], [
            {"type": "message_end", "turn": 1, "stop_reason": "stop", "text": "成功"},
        ])
        for kind in ("turn_start", "message_start", "message_update", "turn_end"):
            self.assertEqual(sum(e["type"] == kind for e in events), 1)
        self.assertIn("context_overflow", [e["type"] for e in events])
        reopened = SessionStore.open(self.path)
        self.assertEqual(len(reopened.get_branch()), 7)
        self.assertEqual(reopened.get_messages().count(text("user", "继续")), 1)
        self.assertNotIn(b"diagnostics", self.path.read_bytes())
        self.assertEqual(AgentSession(AsyncMock(), {}, initial_store=reopened).messages, history)

    async def test_stream_with_empty_failed_attempt_only_emits_final_reply(self):
        async def stream(fail):
            if fail:
                raise RuntimeError("context window exceeded")
            choice = SimpleNamespace(delta=SimpleNamespace(content="完成", tool_calls=[]), finish_reason="stop")
            yield SimpleNamespace(choices=[choice])

        message = SimpleNamespace(content=SUMMARY, tool_calls=[])
        summary = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])
        create = AsyncMock(side_effect=[stream(True), summary, stream(False)])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        events = []
        history = await self.session(OpenAIChatModel(client, "demo")).prompt("继续", on_event=events.append)
        self.assertEqual(history[-1], answer("完成"))
        self.assertEqual([e["delta"] for e in events if e["type"] == "text_delta"], ["完成"])
        self.assertEqual(sum(e["type"] == "message_end" for e in events), 1)

    async def test_no_retry_after_partial_stream_even_if_adapter_returns_empty_error(self):
        async def fail(history, *, on_text_delta):
            on_text_delta("部分回答")
            return OVERFLOW
        model = AsyncMock(side_effect=fail)
        events = []
        history = await self.session(model).prompt("继续", on_event=events.append)
        self.assertEqual(history[-1], OVERFLOW)
        model.assert_awaited_once()

    async def test_second_overflow_is_final(self):
        model = AsyncMock(side_effect=[OVERFLOW, answer(SUMMARY), OVERFLOW])
        history = await self.session(model).prompt("继续")
        self.assertEqual(history[-1], OVERFLOW)
        self.assertEqual(model.await_count, 3)
        self.assertEqual(sum(m.get("stop_reason") == "error" for m in self.store.get_messages()), 1)

    async def test_threshold_compaction_already_used_the_attempt(self):
        self.store.append_message(text("user", "请待命"))
        self.store.append_message({**answer("好的"), "usage": {"total_tokens": 3584}})
        # 保留完整一轮，只发一次历史摘要请求。
        model = AsyncMock(side_effect=[answer(SUMMARY), OVERFLOW])
        events = []
        history = await self.session(model).prompt("继续", on_event=events.append, stream_text=False)
        self.assertEqual(history[-1], OVERFLOW)
        self.assertNotIn("context_overflow", [e["type"] for e in events])
        self.assertEqual(model.await_count, 2)

    async def test_tool_and_pending_steering_are_not_replayed(self):
        call = {"role": "assistant", "stop_reason": "tool_use", "content": [
            {"type": "tool_call", "id": "r", "name": "read", "arguments": {}},
        ]}
        async def read():
            session.steer("按原样返回")
            return [{"type": "text", "text": "x" * 40}]
        tool = AsyncMock(side_effect=read)
        model = AsyncMock(side_effect=[call, OVERFLOW, answer(SUMMARY), answer(PREFIX), answer("完成")])
        session = AgentSession(model, {"read": tool}, initial_store=self.store, context_budget=self.budget)
        history = await session.prompt("读文件")
        tool.assert_awaited_once()
        self.assertEqual(history[-2], text("user", "按原样返回"))
        self.assertEqual(self.store.get_messages().count(text("user", "按原样返回")), 1)
        self.assertEqual([m["role"] for m in history], ["user", "assistant", "tool_result", "user", "assistant"])
        self.assertEqual(len(SessionStore.open(self.path).get_branch()), 10)

    async def test_no_auto_no_history_or_non_overflow(self):
        for budget, error in [(None, OVERFLOW), (ContextBudget(4096, auto_compact=False), OVERFLOW),
                              (self.budget, build_model_error(ConnectionError("offline"))),
                              (self.budget, {**OVERFLOW, "content": answer("部分正文")["content"]})]:
            model = AsyncMock(return_value=error)
            session = AgentSession(model, {}, initial_store=self.store, context_budget=budget, retry={"max_retries": 0})
            self.assertEqual((await session.prompt("继续"))[-1], error)
            model.assert_awaited_once()
        model = AsyncMock(return_value=OVERFLOW)
        session = AgentSession(model, {}, context_budget=self.budget, store_factory=lambda: self.store)
        self.assertEqual((await session.prompt("首轮"))[-1], OVERFLOW)
        model.assert_awaited_once()

    async def test_summary_failure_or_cancel_leaves_original_branch(self):
        before = self.path.read_bytes()
        for response, expected in [(answer("无效摘要"), SummaryError), (asyncio.CancelledError(), asyncio.CancelledError)]:
            model = AsyncMock(side_effect=[OVERFLOW, response])
            with self.assertRaises(expected):
                await self.session(model).prompt("继续")
            self.assertEqual(model.await_count, 2)
            self.assertEqual(self.path.read_bytes(), before)
