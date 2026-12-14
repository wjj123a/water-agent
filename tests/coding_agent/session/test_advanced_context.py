import asyncio
import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from water_agent import ModelOptions, ModelSpec
from water_agent.ai.registry import RegisteredModel
from water_agent.coding_agent.compaction import (
    ContextBudget,
    ContextBudgetExceeded,
    SummaryError,
    build_usage_context,
    estimate_context_tokens,
    is_usage_valid,
    resolve_context_budget,
)
from water_agent.coding_agent.compaction.files import collect_files
from water_agent.coding_agent.extensions import ExtensionAPI
from water_agent.coding_agent.modes.interactive import run_interactive
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore, build_session_context
from water_agent.coding_agent.session.tree import build_tree_rows

SPEC = ModelSpec("openai", "test", "openai-completions", context_window=128000, max_output_tokens=16384)
SUMMARY = "## 目标\n记录\n## 约束与偏好\n无\n## 进展\n完成\n## 关键决策\n无\n## 下一步\n复测\n## 关键上下文\n仅旧分支"


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def reply(value="ok", tokens=100):
    return {**text("assistant", value), "stop_reason": "stop", "usage": {"total_tokens": tokens}}


def tool(name, path, identity, **result):
    return [{"role": "assistant", "stop_reason": "tool_use", "content": [
                {"type": "tool_call", "name": name, "id": identity, "arguments": {"path": path}}]},
            {**text("tool_result", "done"), "tool_call_id": identity, "tool_name": name, "is_error": False, **result}]


class ContextTests(unittest.TestCase):
    def test_usage_needs_matching_origin_and_positive_usage(self):
        system = text("system", "first")
        tools = [{"name": "read", "parameters": {"type": "object"}}]
        context = build_usage_context(SPEC, tools, [system])
        self.assertEqual(context, build_usage_context(SPEC, [dict(reversed(list(tools[0].items())))], [system]))
        self.assertNotIn("first", str(context))
        message = {**reply(tokens=5000), "usage_context": asdict(context)}
        self.assertTrue(is_usage_valid(message, context))
        self.assertFalse(is_usage_valid(reply(), context))
        for changed in [build_usage_context(replace(SPEC, **change), tools, [system])
                        for change in ({"model_id": "other"}, {"api": "openai-responses"}, {"provider": "agnes"})] + [
            build_usage_context(SPEC, tools, [text("system", "new")]),
            build_usage_context(SPEC, [{"name": "read", "parameters": {}}], [system]),
        ]:
            self.assertFalse(is_usage_valid(message, changed))
        for invalid in ({"stop_reason": "error"}, {"stop_reason": "aborted"}, {"usage": {"total_tokens": 0}}):
            self.assertFalse(is_usage_valid({**message, **invalid}, context))
        messages = [system, message, text("user", "hi")]
        valid = estimate_context_tokens(messages, tool_definitions=tools, model=SPEC)
        self.assertEqual((valid.tokens, valid.last_usage_index), (5001, 1))
        invalidated = estimate_context_tokens(messages, tool_definitions=tools * 2, model=SPEC)
        self.assertIsNone(invalidated.last_usage_index)
        self.assertEqual(message["usage"]["total_tokens"], 5000)

    def test_effective_window_and_reservation(self):
        configured = ContextBudget(100000, 4096, auto_compact=False, keep_recent_tokens=123)
        self.assertEqual(resolve_context_budget(SPEC, ModelOptions(max_output_tokens=8192), configured),
                         ContextBudget(100000, 8192, auto_compact=False, keep_recent_tokens=123))
        self.assertEqual(resolve_context_budget(SPEC, ModelOptions(), configured), configured)
        self.assertIsNone(resolve_context_budget(None, ModelOptions(), None))
        with self.assertRaises(ValueError):
            resolve_context_budget(SPEC, ModelOptions(max_output_tokens=1000), ContextBudget(1000))

    def test_verified_files_only_and_modification_wins(self):
        messages = [*tool("read", "a.py", "1"), *tool("write", "b.py", "2"),
                    *tool("edit", "a.py", "3"), *tool("edit", "failed.py", "4", is_error=True),
                    *tool("read", "unknown.py", "5", is_synthetic=True), *tool("read", "c.py", "6"),
                    *tool("write", "skip.py", "7", status="skipped"), tool("write", "no.py", "8")[0]]
        self.assertEqual(collect_files(messages, [{"read": ["c.py", "old.py"], "modified": ["b.py"]}]),
                         {"read": ["c.py", "old.py"], "modified": ["a.py", "b.py"]})


class AdvancedSessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = SessionStore.create(self.root / "session.jsonl", cwd=self.root)
        self.api = ExtensionAPI(self.root)
        self.addCleanup(self.api.close)

    def seed(self):
        self.common = self.store.append_message(text("user", "common-secret"))
        self.other = self.store.append_message(reply("unrelated-secret"))
        self.store.branch(self.common)
        self.target = self.store.append_message(reply("target-secret"))
        self.store.branch(self.common)
        self.first = self.store.append_message(reply("left-1"))
        self.store.append_message(text("user", "left-2"))
        self.source = self.store.append_message(reply("left-3"))

    def session(self, model):
        return AgentSession(model, {}, initial_store=self.store, extensions=self.api)

    async def test_source_persisted_and_reestimated_after_restart(self):
        send = AsyncMock(return_value=reply(tokens=4000))
        model = RegisteredModel(SPEC, send)
        session = AgentSession(model, {}, initial_store=self.store, system_prompt="rules")
        await session.prompt("hello")
        store = SessionStore.open(self.store.path)
        self.assertEqual(store.get_messages()[-1]["usage_context"]["model_id"], "test")
        resumed = AgentSession(model, {}, initial_store=store, system_prompt="different")
        self.assertIsNone(estimate_context_tokens(resumed.messages, model=SPEC).last_usage_index)
        self.assertEqual(resumed.usage_stats.total_tokens, 4000)
        same = AgentSession(model, {}, initial_store=store, system_prompt="rules")
        self.assertEqual(estimate_context_tokens(same.messages, model=SPEC).usage_tokens, 4000)

    async def test_per_request_output_budget_is_not_sticky(self):
        send = AsyncMock(return_value=reply())
        session = AgentSession(RegisteredModel(SPEC, send), {}, context_budget=ContextBudget(100, 10))
        with self.assertRaises(ContextBudgetExceeded):
            await session.prompt("x" * 80, options={"max_output_tokens": 90})
        send.assert_not_awaited()
        self.assertEqual(session.context_budget.available, 90)
        await session.prompt("x" * 80)
        send.assert_awaited_once()

    async def test_model_switch_validates_reserve_and_does_not_reuse_old_usage(self):
        send = AsyncMock(side_effect=[reply(tokens=5000), reply()])
        models = {"a": SPEC, "b": replace(SPEC, model_id="small", context_window=100, max_output_tokens=50),
                  "bad": replace(SPEC, model_id="too-small", context_window=10, max_output_tokens=10)}
        def select(name, images):
            return RegisteredModel(models[name], send)
        session = AgentSession(select("a", False), {}, initial_store=self.store, resolve_model=select,
                               model_name="a", model_options={"max_output_tokens": 20})
        await session.prompt("hello")
        self.assertEqual(session.context_budget.reserve_tokens, 20)
        before = self.store.path.read_bytes()
        with self.assertRaises(ValueError):
            session.set_model("bad")
        self.assertEqual(self.store.path.read_bytes(), before)
        session.set_model("b")
        self.assertEqual(session.context_budget.available, 80)
        await session.prompt("again")
        self.assertEqual(send.await_count, 2)
        self.assertEqual(session.usage_stats.total_tokens, 5100)

    async def test_summary_only_uses_departed_suffix_and_is_visible_after_reopen(self):
        self.seed()
        model = AsyncMock(return_value=reply(SUMMARY))
        session = self.session(model)
        before = self.store.path.read_bytes()
        new_id = await session.navigate_tree(self.target, summarize=True, custom_instructions="保留测试结论")
        model.assert_awaited_once()
        self.assertFalse(model.await_args.kwargs["allow_tools"])
        sent = str(model.await_args.args)
        for word in ("left-1", "left-2", "left-3", "保留测试结论"):
            self.assertIn(word, sent)
        for word in ("unrelated-secret", "common-secret", "target-secret"):
            self.assertNotIn(word, sent)
        data = self.store.path.read_bytes()
        self.assertTrue(data.startswith(before))
        row = json.loads(data[len(before):])
        self.assertEqual((row["type"], row["parent_id"], row["from_id"]), ("branch_summary", self.target, self.source))
        restored = SessionStore.open(self.store.path)
        self.assertEqual(new_id, restored.leaf_id)
        self.assertEqual(AgentSession(model, {}, initial_store=restored).messages, session.messages)
        self.assertIn("仅旧分支", str(session.messages))
        self.assertNotIn("left-1", str(session.messages))
        self.assertIn("分支摘要", str(build_tree_rows(session.get_tree(), new_id)))
        session.branch(self.other)
        self.assertNotIn("仅旧分支", str(session.messages))
        self.assertEqual(self.store.get_branch(self.target)[-1]["id"], self.target)

    async def test_skip_or_move_forward_needs_no_summary_call(self):
        self.seed()
        model = AsyncMock()
        session = self.session(model)
        await session.navigate_tree(self.first)
        await session.navigate_tree(self.source, summarize=True)
        model.assert_not_awaited()
        self.assertEqual(session.leaf_id, self.source)

    async def test_failure_abort_or_write_failure_leaves_branch_unchanged(self):
        self.seed()
        before = self.store.path.read_bytes()
        for error, expected in [(RuntimeError("bad"), SummaryError), (asyncio.CancelledError(), asyncio.CancelledError)]:
            session = self.session(AsyncMock(side_effect=error))
            with self.assertRaises(expected):
                await session.navigate_tree(self.target, summarize=True)
        session = self.session(AsyncMock(return_value=reply(SUMMARY)))
        with patch.object(self.store, "_write_row", side_effect=OSError("full")), self.assertRaises(OSError):
            await session.navigate_tree(self.target, summarize=True)
        self.assertEqual(self.store.path.read_bytes(), before)
        self.assertEqual(session.leaf_id, self.source)
        self.assertIn("left-3", str(session.messages))

    async def test_summary_and_following_compaction_keep_files_and_replay(self):
        self.seed()
        for msg in tool("read", "left.py", "read"):
            self.store.append_message(msg)
        session = self.session(AsyncMock(return_value=reply(SUMMARY)))
        node = await session.navigate_tree(self.target, summarize=True)
        self.assertIn("left.py", str(session.messages[-1]))
        session.fork(node)
        self.assertNotIn("left.py", str(session.messages))
        self.store.append_message(text("user", "end"))
        self.store.append_message(reply("end"))
        session = self.session(AsyncMock(return_value=reply(SUMMARY)))
        await session.compact(keep_recent_tokens=2)
        latest = self.store.get_branch()[-1]
        self.assertEqual(latest["files"], {"read": ["left.py"], "modified": []})
        self.assertEqual(session.messages, build_session_context(SessionStore.open(self.store.path).get_branch()).to_messages())

    async def test_successive_compression_only_tracks_files_in_removed_prefix(self):
        for message in [text("user", "start"), *tool("read", "a.py", "one"),
                        *tool("edit", "failed.py", "bad", is_error=True), text("user", "end"), reply("ok")]:
            self.store.append_message(message)
        model = AsyncMock(return_value=reply(SUMMARY))
        await self.session(model).compact(keep_recent_tokens=2)
        self.assertEqual(self.store.get_branch()[-1]["files"], {"read": ["a.py"], "modified": []})
        for message in [*tool("write", "a.py", "two"), *tool("read", "b.py", "three"),
                        text("user", "end"), reply("ok")]:
            self.store.append_message(message)
        session = self.session(model)
        await session.compact(keep_recent_tokens=2)
        self.assertEqual(self.store.get_branch()[-1]["files"], {"read": ["b.py"], "modified": ["a.py"]})
        self.assertNotIn("failed.py", str(session.messages))

    async def test_tree_hook_can_cancel_or_supply_summary_without_mutating_history(self):
        self.seed()
        session = self.session(AsyncMock())
        before = self.store.path.read_bytes()
        def cancel(event):
            event["entries"].clear()
            return {"cancel": True}
        remove = self.api.on("session_before_tree", cancel)
        self.assertIsNone(await session.navigate_tree(self.target, summarize=True))
        self.assertEqual(self.store.path.read_bytes(), before)
        remove()
        self.api.on("session_before_tree", lambda e: {"summary": "扩展分支摘要"})
        await session.navigate_tree(self.target, summarize=True)
        self.assertIn("扩展分支摘要", str(session.messages))
        session.model.assert_not_awaited()

    async def test_compaction_hook_failure_isolation_and_override(self):
        self.seed()
        session = self.session(AsyncMock())
        before = self.store.path.read_bytes()
        failures = []
        self.api.on("session_compact_failed", failures.append)
        for result in ({"summary": ""}, {"first_kept_entry_id": "fake"}, {"cancel": 1}, "bad"):
            remove = self.api.on("session_before_compact", lambda e: result)
            with self.assertRaises(ValueError):
                await session.compact(keep_recent_tokens=2)
            remove()
        remove = self.api.on("session_before_compact", Mock(side_effect=RuntimeError("error")))
        with self.assertRaises(RuntimeError):
            await session.compact(keep_recent_tokens=2)
        remove()
        self.assertEqual(len(failures), 5)
        self.assertEqual(self.store.path.read_bytes(), before)
        remove = self.api.on("session_before_compact", lambda e: {"cancel": True})
        self.assertIsNone(await session.compact(keep_recent_tokens=2))
        remove()
        self.api.on("session_before_compact", lambda e: {"summary": "自定义摘要"})
        await session.compact(keep_recent_tokens=2)
        self.assertEqual(self.store.get_branch()[-1]["summary"], "自定义摘要")
        session.model.assert_not_awaited()

    async def test_interactive_summary_option(self):
        self.seed()
        session = self.session(AsyncMock(return_value=reply(SUMMARY)))
        rows = build_tree_rows(session.get_tree(), session.leaf_id)
        index = next(i for i, (key, _) in enumerate(rows, 1) if key == self.target)
        output = []
        await run_interactive(session, read_line=AsyncMock(side_effect=["/tree --summary", str(index), "/exit"]),
                              write_line=output.append)
        self.assertIn("分支摘要", str(output))
        self.assertEqual(self.store.get_branch()[-1]["type"], "branch_summary")

    async def test_interactive_cancel_does_not_commit_tree(self):
        self.seed()
        before = self.store.path.read_bytes()
        entered = asyncio.Event()
        async def wait_for_cancel(messages, **kwargs):
            entered.set()
            await asyncio.Event().wait()
        session = self.session(wait_for_cancel)
        rows = build_tree_rows(session.get_tree(), session.leaf_id)
        index = next(i for i, (key, _) in enumerate(rows, 1) if key == self.target)
        commands = iter(["/tree --summary", str(index), "/cancel", "/exit"])
        async def read_line(prompt):
            command = next(commands)
            if command == "/cancel":
                await asyncio.wait_for(entered.wait(), 2)
            return command
        output = []
        await run_interactive(session, read_line=read_line, write_line=output.append)
        self.assertIn("已取消", str(output))
        self.assertEqual(session.leaf_id, self.source)
        self.assertEqual(self.store.path.read_bytes(), before)
        session.branch(self.target)
        self.assertEqual(session.leaf_id, self.target)

    async def test_failed_tree_hook_or_invalid_summary_does_not_switch(self):
        self.seed()
        before = self.store.path.read_bytes()
        session = self.session(AsyncMock(return_value=reply("invalid summary")))
        for handler, error in [(lambda event: {"target_id": self.other}, ValueError),
                               (Mock(side_effect=OSError("bad hook")), RuntimeError)]:
            remove = self.api.on("session_before_tree", handler)
            with self.assertRaises(error):
                await session.navigate_tree(self.target, summarize=True)
            remove()
        session.model.assert_not_awaited()
        with self.assertRaises(SummaryError):
            await session.navigate_tree(self.target, summarize=True)
        self.assertEqual(self.store.path.read_bytes(), before)
        self.assertEqual(session.leaf_id, self.source)

    async def test_automatic_compaction_allows_safe_custom_summary(self):
        for message in [text("user", "older"), reply("answer"), text("user", "new"), reply("ok", 4096)]:
            self.store.append_message(message)
        def customize(event):
            self.assertTrue(event["automatic"])
            event["plan"]["kept_messages"].clear()
            return {"summary": "测试摘要"}
        self.api.on("session_before_compact", customize)
        model = AsyncMock(return_value=reply())
        session = AgentSession(model, {}, initial_store=self.store, extensions=self.api,
                               context_budget=ContextBudget(4096, 512, keep_recent_tokens=2))
        await session.prompt("continue")
        model.assert_awaited_once()
        self.assertIn("测试摘要", str(model.await_args.args))
        self.assertIn("new", str(model.await_args.args))
        self.assertEqual(self.store.get_branch()[-3]["type"], "compaction")

    async def test_failure_notice_cannot_mask_summary_error(self):
        self.seed()
        before = self.store.path.read_bytes()
        notice = Mock(side_effect=RuntimeError("observer failed"))
        self.api.on("session_compact_failed", notice)
        session = self.session(AsyncMock(return_value=reply("invalid")))
        with patch("sys.stderr"), self.assertRaises(SummaryError):
            await session.compact(keep_recent_tokens=2)
        notice.assert_called_once_with({"type": "session_compact_failed", "error_type": "SummaryError",
                                        "automatic": False, "leaf_id": self.source})
        self.assertEqual(self.store.path.read_bytes(), before)

    async def test_fork_after_branch_summary_reopens_without_original_siblings(self):
        self.seed()
        session = self.session(AsyncMock(return_value=reply(SUMMARY)))
        leaf = await session.navigate_tree(self.target, summarize=True)
        after = self.store.append_message(text("user", "after"))
        fork = self.store.fork(after)
        restored = SessionStore.open(fork.path)
        self.assertEqual(restored.leaf_id, leaf)
        self.assertEqual(session.messages, build_session_context(restored.get_branch()).to_messages())
        self.assertNotIn("unrelated-secret", fork.path.read_text(encoding="utf-8"))

    async def test_short_write_rolls_back_branch_record(self):
        self.seed()
        before = self.store.path.read_bytes()
        session = self.session(AsyncMock(return_value=reply(SUMMARY)))
        with self.store.path.open("r+b", buffering=0) as raw:
            writer = Mock(wraps=raw)
            writer.write.side_effect = lambda data: raw.write(data[:16])
            with patch.object(Path, "open") as opened:
                opened.return_value.__enter__.return_value = writer
                with self.assertRaises(OSError):
                    await session.navigate_tree(self.target, summarize=True)
        self.assertEqual(self.store.path.read_bytes(), before)
        self.assertEqual(session.leaf_id, self.source)

    async def test_oversized_hook_result_cannot_replace_active_context(self):
        self.seed()
        before = self.store.path.read_bytes()
        self.api.on("session_before_compact", lambda e: {"summary": "x" * 800})
        session = AgentSession(AsyncMock(), {}, initial_store=self.store, extensions=self.api,
                               context_budget=ContextBudget(100))
        with self.assertRaises(ContextBudgetExceeded):
            await session.compact(keep_recent_tokens=2)
        self.assertEqual(self.store.path.read_bytes(), before)
        self.assertEqual(self.store.leaf_id, self.source)
