import os
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent import create_agent
from water_agent.agent.loop import run_agent
from water_agent.agent.messages import check_tool_pairs
from water_agent.coding_agent.compaction import ContextBudget
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore, build_session_context


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def reply(value, reason="stop"):
    return {**text("assistant", value), "stop_reason": reason}


SUMMARY = "## 目标\n问候\n## 约束与偏好\n无\n## 进展\n已问候\n## 关键决策\n无\n## 下一步\n继续\n## 关键上下文\n问候"
CALL = {"type": "tool_call", "id": "w1", "name": "write", "arguments": {"path": "a", "content": "x"}}


class ReplyReplayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "demo.jsonl"
        self.store = SessionStore.create(self.path, cwd=self.root)

    async def test_same_process_and_restart_send_identical_history_after_failure(self):
        for reason in ("error", "aborted"):
            with self.subTest(reason=reason):
                path = self.root / f"{reason}.jsonl"
                store = SessionStore.create(path, cwd=self.root)
                failed = {**reply("失败片段", reason), "error_message": "内部诊断", "error_code": "private"}
                model = AsyncMock(side_effect=[failed, reply("完成")])
                session = AgentSession(model, {}, initial_store=store, system_prompt="规则")
                first = await session.prompt("第一问")
                self.assertEqual(first[-1], failed)
                before = path.read_bytes()
                self.assertEqual(store.get_messages(), [text("user", "第一问"), reply("失败片段", reason)])
                self.assertNotIn("内部诊断", before.decode())
                self.assertNotIn("private", before.decode())
                self.assertEqual(session.messages, [text("system", "规则"), text("user", "第一问")])
                copy_path = path.with_suffix(".copy")
                copy_path.write_bytes(before)
                restart = AsyncMock(return_value=reply("完成"))
                other = AgentSession(restart, {}, initial_store=SessionStore.open(copy_path), system_prompt="规则")
                self.assertEqual(session.messages, other.messages)
                expected = [*session.messages, text("user", "继续")]
                await session.prompt("继续")
                await other.prompt("继续")
                for client in (model, restart):
                    self.assertEqual(client.await_args.args[0][:-1], expected)
                for source in (path, copy_path):
                    self.assertTrue(source.read_bytes().startswith(before))
                    self.assertEqual(len(SessionStore.open(source).get_messages()), 4)

    async def test_sdk_stream_error_still_reports_partial_text_and_ends_once(self):
        async def stream():
            delta = SimpleNamespace(content="半句话", tool_calls=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)])
            raise ConnectionError("offline")

        answer = SimpleNamespace(message=SimpleNamespace(content="恢复", tool_calls=[]), finish_reason="stop")
        create = AsyncMock(side_effect=[stream(), SimpleNamespace(choices=[answer])])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        events = []
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}):
            async with create_agent("demo", cwd=self.root, persist=False, client_factory=Mock(return_value=client)) as agent:
                agent.subscribe(events.append)
                failed = await agent.prompt("提问")
                self.assertEqual((failed.text, failed.error), ("半句话", "offline"))
                self.assertEqual([e["type"] for e in events], [
                    "agent_start", "turn_start", "message_start", "text_delta", "message_update",
                    "message_end", "turn_end", "agent_end",
                ])
                self.assertFalse(events[-1]["ok"])
                self.assertEqual(agent.messages, [text("user", "提问")])
                await agent.prompt("再试", stream=False)
        self.assertEqual(create.await_args.kwargs["messages"],
                         [{"role": "user", "content": "提问"}, {"role": "user", "content": "再试"}])

    async def test_failed_call_does_not_create_a_synthetic_tool_result(self):
        self.store.append_message(text("user", "请求"))
        failed = {"role": "assistant", "content": [CALL], "stop_reason": "aborted"}
        node = self.store.append_message(failed)
        write = AsyncMock()
        model = AsyncMock(return_value=reply("继续"))
        store = SessionStore.open_for_workspace(self.path, cwd=self.root)
        session = AgentSession(model, {"write": write}, initial_store=store)
        self.assertEqual(session.messages, [text("user", "请求")])
        self.assertEqual(store.recovery_results(), [])
        await session.prompt("继续")
        self.assertEqual([m["role"] for m in store.get_messages()], ["user", "assistant", "user", "assistant"])
        self.assertEqual(store.get_messages()[1], failed)
        session.branch(node)
        self.assertEqual(session.messages, [text("user", "请求")])
        self.assertEqual(session.leaf_id, node)
        write.assert_not_awaited()

    async def test_old_synthetic_receipt_for_failed_call_is_not_replayed(self):
        self.store.append_message(text("user", "请求"))
        self.store.append_message({"role": "assistant", "content": [CALL], "stop_reason": "error"})
        self.store.append_message({**text("tool_result", "执行未知"), "tool_call_id":"w1",
                                   "tool_name":"write", "is_error":True, "is_synthetic":True})
        self.store.append_message(text("user", "继续"))
        before = self.path.read_bytes()
        restored = SessionStore.open_for_workspace(self.path, cwd=self.root)
        self.assertEqual(build_session_context(restored.get_branch()).to_messages(),
                         [text("user", "请求"), text("user", "继续")])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(len(restored.get_messages()), 4)

    async def test_direct_loop_retains_length_and_tool_error_but_excludes_old_failed_text_from_budget(self):
        valid = [text("user", "开始"), reply("截断", "length"),
                 {"role":"assistant", "content":[CALL], "stop_reason":"tool_use"},
                 {**text("tool_result", "失败"), "tool_call_id":"w1", "tool_name":"write", "is_error":True}]
        messages = [*valid, reply("x" * 10000, "error"), text("user", "继续")]
        before = deepcopy(messages)
        model = AsyncMock(return_value=reply("完成"))
        history = await run_agent(messages, model, {}, context_budget=ContextBudget(500))
        self.assertEqual(history, [*valid, text("user", "继续"), reply("完成")])
        self.assertEqual(messages, before)
        check_tool_pairs(history)

    async def test_failed_save_retries_before_next_model_request(self):
        fail = reply("片段", "error")
        model = AsyncMock(side_effect=[fail, reply("好")])
        session = AgentSession(model, {}, initial_store=self.store)
        append = self.store.append_message

        def interrupt(message):
            if message == fail:
                raise OSError("磁盘已满")
            return append(message)

        with patch.object(self.store, "append_message", side_effect=interrupt):
            with self.assertRaises(OSError):
                await session.prompt("问题")
            with self.assertRaises(OSError):
                await session.prompt("不可提交")
            model.assert_awaited_once()
        await session.prompt("继续")
        self.assertEqual(model.await_args.args[0][:-1], [text("user","问题"), text("user","继续")])
        self.assertEqual(self.store.get_messages(), [text("user","问题"), fail, text("user","继续"), reply("好")])

    async def test_compaction_uses_visible_entries_for_summary_and_cut(self):
        self.store.append_message(text("user", "早期问题"))
        self.store.append_message(reply("错误片段", "error"))
        kept = self.store.append_message(text("user", "最近的问题比较长"))
        self.store.append_message(reply("中止片段", "aborted"))
        model = AsyncMock(return_value=reply(SUMMARY))
        session = AgentSession(model, {}, initial_store=self.store)
        await session.compact(keep_recent_tokens=1)
        self.assertEqual(self.store.get_branch()[-1]["first_kept_entry_id"], kept)
        self.assertNotIn("片段", str(model.await_args.args[0]))
        self.assertEqual(session.messages[-1], text("user", "最近的问题比较长"))
        restored = AgentSession(model, {}, initial_store=SessionStore.open(self.path))
        self.assertEqual(restored.messages, session.messages)
        self.assertEqual(len(self.store.get_messages()), 4)
