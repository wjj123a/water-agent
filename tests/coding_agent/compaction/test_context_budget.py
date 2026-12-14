import io
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.compaction import ContextBudget, ContextBudgetExceeded, estimate_context_tokens
from water_agent.coding_agent.main import main
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_request_counts_system_and_input_without_committing_rejected_turn(self):
        model = AsyncMock(return_value=text("assistant", "ok"))
        new_store = Mock()
        session = AgentSession(model, {}, system_prompt="abcd", store_factory=new_store,
                               context_budget=ContextBudget(3, 1))
        with self.assertRaises(ContextBudgetExceeded) as caught:
            await session.prompt("abcde")
        self.assertIsNone(caught.exception.completed_history)
        self.assertEqual(session.messages, [text("system", "abcd")])
        model.assert_not_awaited()
        new_store.assert_not_called()
        await session.prompt("abcd")
        model.assert_awaited_once()

    async def test_tool_definitions_count_only_without_reported_usage(self):
        definitions = [{"name": "read", "description": "x" * 200}]
        model = AsyncMock()
        with self.assertRaises(ContextBudgetExceeded):
            await run_agent([text("user", "hi")], model, {}, tool_definitions=definitions,
                            context_budget=ContextBudget(30))
        model.assert_not_awaited()
        messages = [{**text("assistant", "ok"), "usage": {"total_tokens": 27}}, text("user", "hi")]
        self.assertEqual(estimate_context_tokens(messages, tool_definitions=definitions).tokens, 28)

    async def test_tool_result_blocks_second_request_and_preserves_completed_steps(self):
        for streaming in (True, False):
            with self.subTest(streaming=streaming), TemporaryDirectory() as root:
                path = Path(root) / "demo.jsonl"
                call = {"role": "assistant", "stop_reason": "tool_use", "usage": {"total_tokens": 80},
                        "content": [{"type": "tool_call", "name": "read", "id": "r", "arguments": {}}]}
                model = AsyncMock(side_effect=[call, AssertionError("超预算后再次发起请求")])
                read = AsyncMock(return_value=[{"type": "text", "text": "abcdefgh"}])
                session = AgentSession(model, {"read": read}, context_budget=ContextBudget(100, 20),
                                       store_factory=lambda: SessionStore.create(path, cwd=root))
                events = []
                with self.assertRaisesRegex(ContextBudgetExceeded, "82.*80"):
                    await session.prompt("读文件", on_event=events.append, stream_text=streaming)
                self.assertEqual(model.await_count, 1)
                read.assert_awaited_once()
                self.assertEqual([m["role"] for m in session.messages], ["user", "assistant", "tool_result"])
                self.assertEqual(SessionStore.open_recent(root, cwd=root).get_messages(), session.messages)
                self.assertEqual(sum(e["type"] == "message_end" for e in events), 1)

    async def test_unsent_follow_up_does_not_enter_history(self):
        reply = {**text("assistant", "ok"), "usage": {"total_tokens": 80}}
        model = AsyncMock(return_value=reply)
        session = AgentSession(model, {}, context_budget=ContextBudget(100, 20))
        session.follow_up("continue")
        with self.assertRaises(ContextBudgetExceeded):
            await session.prompt("hi")
        self.assertEqual(session.messages, [text("user", "hi"), reply])
        self.assertEqual(model.await_count, 1)

    async def test_budget_is_optional_and_exact_limit_still_calls_model(self):
        model = AsyncMock(return_value=text("assistant", "ok"))
        messages = [text("user", "abcd")]
        await run_agent(messages, model, {}, context_budget=ContextBudget(2, 1))
        await run_agent([text("user", "x" * 10000)], model, {})
        self.assertEqual(model.await_count, 2)


class CliBudgetTests(unittest.TestCase):
    def test_both_modes_reject_over_budget_before_calling_provider(self):
        for interactive in (False, True):
            with self.subTest(interactive=interactive), TemporaryDirectory() as root:
                create = AsyncMock()
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
                                         close=AsyncMock())
                args = ["--model", "demo", "--cwd", root, "--no-tools", "-nc",
                        "--context-window", "3", "--reserve-tokens", "1"]
                args.extend(["--interactive"] if interactive else ["中文问"])
                with (
                    patch.object(Path, "home", return_value=Path(root)),
                    patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True),
                    patch.object(sys, "stdin", io.StringIO("中文问\n/exit\n")),
                    redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err,
                ):
                    code = main(args, client_factory=Mock(return_value=client))
                self.assertEqual(code, 0 if interactive else 1)
                self.assertIn("预算", out.getvalue() + err.getvalue())
                create.assert_not_awaited()
                client.close.assert_awaited_once()
                self.assertFalse(list(Path(root).rglob("*.jsonl")))

    def test_invalid_budget_is_rejected_before_client_creation(self):
        for options in [["--context-window", "0"], ["--reserve-tokens", "20"],
                        ["--context-window", "20", "--reserve-tokens", "20"]]:
            factory = Mock()
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(["--model", "demo", "hi", *options], client_factory=factory)
            self.assertEqual(error.exception.code, 2)
            factory.assert_not_called()
