import asyncio
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.core.app import create_session, run_prompt
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore
from water_agent.coding_agent.tools.write import WRITE_TOOL_DEFINITION, create_write_tool


def answer(text):
    return {"role": "assistant", "content": [{"type": "text", "text": text}], "stop_reason": "stop"}


def read_call():
    return {
        "role": "assistant",
        "content": [{"type": "tool_call", "id": "read-1", "name": "read",
                     "arguments": {"path": "note.txt"}}],
        "stop_reason": "tool_use",
    }


class SessionAutosaveTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = []

    def new_store(self):
        path = self.root / f"{len(self.paths)}.jsonl"
        store = SessionStore.create(path, cwd=self.root)
        self.paths.append(path)
        return store

    def saved(self, index=0):
        return SessionStore.open(self.paths[index]).get_messages()

    async def test_completed_write_survives_cancellation_during_next_model_request(self):
        waiting, release = asyncio.Event(), asyncio.Event()
        write = AsyncMock(wraps=create_write_tool(self.root))
        call = {"type": "tool_call", "id": "w1", "name": "write",
                "arguments": {"path": "sample.txt", "content": "done"}}

        async def model(history):
            if history[-1]["role"] == "user":
                return {"role": "assistant", "stop_reason": "tool_use", "content": [call]}
            self.assertEqual(history[-1]["tool_call_id"], "w1")
            self.assertFalse(history[-1]["is_error"])
            waiting.set()
            await release.wait()
            return answer("完成")

        session = AgentSession(model, {"write": write}, system_prompt="简答", store_factory=self.new_store,
                               tool_definitions=[WRITE_TOOL_DEFINITION])
        task = asyncio.create_task(session.prompt("把 done 写入 sample.txt"))
        try:
            await asyncio.wait_for(waiting.wait(), timeout=3)
            self.assertEqual((self.root / "sample.txt").read_text(encoding="utf-8"), "done")
            self.assertEqual(len(self.paths), 1, "下一次模型请求开始前应已保存完整工具批次")
            saved = self.saved()
            self.assertEqual([m["role"] for m in saved], ["user", "assistant", "tool_result"])
            self.assertEqual(saved[1]["content"], [call])
            self.assertEqual(saved[2]["tool_call_id"], "w1")
            self.assertEqual(saved, session.messages[1:])
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(task.cancelled())
        self.assertEqual(self.saved(), saved)
        resume_model = AsyncMock(return_value=answer("已写入"))
        restored = AgentSession(resume_model, {"write": write}, initial_store=SessionStore.open(self.paths[0]))
        await restored.prompt("之前做了什么？")
        self.assertEqual(resume_model.await_args.args[0][:3], saved)
        self.assertEqual(len(self.saved()), 5)
        write.assert_awaited_once_with(path="sample.txt", content="done")

    async def test_memory_session_keeps_batch_but_not_pending_steering_or_stream_fragments(self):
        async def read(path):
            session.steer("尚未完成的引导")
            return [{"type": "text", "text": "蓝色"}]

        async def model(history, *, on_text_delta):
            if len(history) == 1:
                return read_call()
            self.assertEqual(history[-1]["content"][0]["text"], "尚未完成的引导")
            on_text_delta("回答片段")
            raise asyncio.CancelledError()

        session = AgentSession(model, {"read": read})
        with self.assertRaises(asyncio.CancelledError):
            await session.prompt("读文件", on_event=lambda event: None)
        self.assertIsNone(session.session_file)
        self.assertEqual([m["role"] for m in session.messages], ["user", "assistant", "tool_result"])
        self.assertEqual(session.messages[-1]["content"][0]["text"], "蓝色")

    async def test_two_turns_append_only_new_messages_including_tool_history(self):
        model = AsyncMock(side_effect=[read_call(), answer("蓝色。"), answer("蓝色。")])
        read = AsyncMock(return_value=[{"type": "text", "text": "蓝色"}])
        session = AgentSession(model, {"read": read}, system_prompt="简答", store_factory=self.new_store)
        self.assertEqual(self.paths, [])
        first = await session.prompt("读 note.txt")
        self.assertEqual(self.saved(), first[1:])
        self.assertEqual([m["role"] for m in self.saved()], ["user", "assistant", "tool_result", "assistant"])
        before = self.paths[0].read_bytes()

        second = await session.prompt("什么颜色？")
        self.assertEqual(len(second), 7)
        self.assertEqual(second[0]["role"], "system")
        self.assertEqual(len(self.paths), 1)
        self.assertTrue(self.paths[0].read_bytes().startswith(before))
        self.assertEqual(self.saved(), second[1:])
        read.assert_awaited_once_with(path="note.txt")

    async def test_stream_deltas_and_queued_inputs_are_not_saved_twice(self):
        events = []

        async def model(history, *, on_text_delta):
            text = history[-1]["content"][0]["text"]
            on_text_delta("收到")
            on_text_delta(text)
            return answer("收到" + text)

        session = AgentSession(model, {}, store_factory=self.new_store)
        session.steer("简答")
        session.follow_up("总结")
        history = await session.prompt("你好", on_event=events.append)
        self.assertEqual([m["content"][0]["text"] for m in self.saved()],
                         ["你好", "简答", "收到简答", "总结", "收到总结"])
        self.assertEqual(self.saved(), history)
        self.assertEqual(sum(e["type"] == "text_delta" for e in events), 4)

    async def test_reset_starts_new_file_lazily_and_preserves_old_history(self):
        session = AgentSession(AsyncMock(return_value=answer("好")), {},
                               system_prompt="简答", store_factory=self.new_store)
        first = await session.prompt("第一段")
        session.reset()
        session.reset()
        self.assertEqual(len(self.paths), 1)
        second = await session.prompt("第二段")
        self.assertEqual(len(self.paths), 2)
        self.assertEqual(self.saved(0), first[1:])
        self.assertEqual(self.saved(1), second[1:])

    async def test_exception_and_cancellation_do_not_commit_incomplete_turns(self):
        started = asyncio.Event()

        async def model(history):
            text = history[-1]["content"][0]["text"]
            if text == "异常":
                raise RuntimeError("中断")
            if text == "等待":
                started.set()
                await asyncio.Event().wait()
            return answer("完成")

        session = AgentSession(model, {}, store_factory=self.new_store)
        with self.assertRaisesRegex(RuntimeError, "中断"):
            await session.prompt("异常")
        self.assertEqual(self.paths, [])
        first = await session.prompt("开始")
        task = asyncio.create_task(session.prompt("等待"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(self.saved(), first)
        self.assertEqual(await session.prompt("继续"), self.saved())

    async def test_error_message_keeps_status_without_copying_raw_diagnostics(self):
        reply = {**answer("部分内容"), "stop_reason": "error", "error_message": "内部诊断"}
        session = AgentSession(AsyncMock(return_value=reply), {}, store_factory=self.new_store)
        history = await session.prompt("继续")
        self.assertEqual(history[-1]["error_message"], "内部诊断")
        self.assertEqual(self.saved()[-1], {**answer("部分内容"), "stop_reason": "error"})
        self.assertNotIn("内部诊断", self.paths[0].read_text(encoding="utf-8"))

    async def test_retry_partial_save_before_next_request_without_repeating_tool(self):
        model = AsyncMock(side_effect=[read_call(), answer("对。")])
        read = AsyncMock(return_value=[{"type": "text", "text": "蓝色"}])
        store = self.new_store()
        session = AgentSession(model, {"read": read}, store_factory=lambda: store)
        append = store.append_message

        def fail_on_result(message):
            if message["role"] == "tool_result":
                raise OSError("磁盘已满")
            return append(message)

        with patch.object(store, "append_message", side_effect=fail_on_result):
            with self.assertRaisesRegex(OSError, "磁盘已满"):
                await session.prompt("读 note.txt")
            self.assertEqual(len(session.messages), 3)
            self.assertEqual(session.messages[-1]["role"], "tool_result")
            self.assertEqual(self.saved(), session.messages[:2])
            with self.assertRaisesRegex(OSError, "磁盘已满"):
                await session.prompt("尚不能提交")
            self.assertEqual(model.await_count, 1)
        history = await session.prompt("是蓝色吗？")
        self.assertEqual(len(history), 5)
        self.assertEqual(self.saved(), history)
        read.assert_awaited_once_with(path="note.txt")
        self.assertEqual(model.await_count, 2)

    async def test_failed_final_answer_save_retries_only_the_unsaved_answer(self):
        model = AsyncMock(side_effect=[read_call(), answer("蓝色。"), answer("对。")])
        read = AsyncMock(return_value=[{"type": "text", "text": "蓝色"}])
        store = self.new_store()
        session = AgentSession(model, {"read": read}, initial_store=store)
        append = store.append_message

        def fail_on_answer(message):
            if message == answer("蓝色。"):
                raise OSError("磁盘已满")
            return append(message)

        with patch.object(store, "append_message", side_effect=fail_on_answer):
            with self.assertRaisesRegex(OSError, "磁盘已满"):
                await session.prompt("读 note.txt")
            self.assertEqual(len(session.messages), 4)
            self.assertEqual(self.saved(), session.messages[:3])
        history = await session.prompt("是蓝色吗？")
        self.assertEqual(len(history), 6)
        self.assertEqual(self.saved(), history)
        self.assertEqual(model.await_count, 3)
        read.assert_awaited_once_with(path="note.txt")

    async def test_application_entry_points_forward_factory_and_close_clients(self):
        reply = SimpleNamespace(content="好", tool_calls=None)
        response = SimpleNamespace(choices=[SimpleNamespace(message=reply, finish_reason="stop")])
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response))),
            close=AsyncMock(),
        )
        options = {"client_factory": Mock(return_value=client), "store_factory": self.new_store}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True):
            async with create_session("demo", **options) as session:
                first = await session.prompt("连续对话")
                self.assertEqual(self.saved(0), first)
            second = await run_prompt("单次提问", "demo", **options)
            self.assertEqual(self.saved(1), second)
        self.assertEqual(client.close.await_count, 2)

    async def test_default_session_does_not_create_files(self):
        with patch.object(SessionStore, "create") as create:
            session = AgentSession(AsyncMock(return_value=answer("好")), {})
            await session.prompt("你好")
            session.reset()
            create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
