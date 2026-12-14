import asyncio
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.main import main, select_session
from water_agent.coding_agent.modes.interactive import run_interactive
from water_agent.coding_agent.session import store as session_store
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


class ForkSessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.path = self.root / "original.jsonl"
        self.store = SessionStore.create(self.path, cwd=self.root)
        self.common = [text("user", "怎么保存？"), text("assistant", "用 JSONL。")]
        self.left = [text("user", "继续讲"), text("assistant", "每行一条。")]
        self.right = [text("user", "换个方案"), text("assistant", "用 SQLite。")]
        self.ids = [self.store.append_message(m) for m in self.common + self.left]
        self.store.branch(self.ids[1])
        self.ids.extend(self.store.append_message(m) for m in self.right)
        self.before = self.path.read_bytes()

    async def script(self, session, *commands):
        lines = []
        inputs = iter(commands)

        async def read(prompt):
            value = next(inputs, None)
            if value is None:
                raise EOFError
            return value

        await asyncio.wait_for(run_interactive(session, read_line=read, write_line=lines.append), 3)
        return "\n".join(lines)

    def test_copy_only_ancestors_and_keep_source_and_ids(self):
        copy = self.store.fork(self.ids[3])
        self.assertNotEqual(copy.path, self.path)
        self.assertEqual(copy.path.parent, self.root)
        self.assertEqual(copy.get_messages(), self.common + self.left[:1])
        self.assertEqual(copy.get_branch(), self.store.get_branch(self.ids[2]))
        header, *rows = [json.loads(line) for line in copy.path.read_bytes().splitlines()]
        original = json.loads(self.before.splitlines()[0])
        self.assertNotEqual(header["id"], original["id"])
        self.assertEqual(header["parent_session_id"], original["id"])
        self.assertEqual(header["fork_before_id"], self.ids[3])
        self.assertEqual(header["cwd"], str(self.root))
        self.assertEqual([row["id"] for row in rows], self.ids[:3])
        self.assertEqual(self.store.leaf_id, self.ids[5])
        self.assertEqual(self.path.read_bytes(), self.before)
        self.path.unlink()
        self.assertEqual(SessionStore.open(copy.path).get_messages(), self.common + self.left[:1])

    def test_resume_distinguishes_copies_with_identical_first_questions(self):
        copies = [self.store.fork(self.ids[2]), self.store.fork(self.ids[4])]
        items = SessionStore.list_sessions(self.root, cwd=self.root)
        self.assertEqual(len(items), 3)
        with patch("builtins.input", return_value="q"), redirect_stderr(io.StringIO()) as output:
            self.assertIsNone(select_session(items))
        menu = output.getvalue()
        self.assertEqual(menu.count("副本"), 2)
        for copy in copies:
            self.assertIn(copy.path.stem[:8], menu)

    def test_filename_collision_and_partial_failure_preserve_source(self):
        with patch("water_agent.coding_agent.session.store.uuid4") as uid:
            uid.return_value.hex = self.path.stem
            with self.assertRaises(FileExistsError):
                self.store.fork(self.ids[2])
        encode = session_store._encode

        def fail_on_second_message(row):
            if row["id"] == self.ids[1]:
                raise OSError("写入中断")
            return encode(row)

        with patch("water_agent.coding_agent.session.store._encode", side_effect=fail_on_second_message):
            with self.assertRaisesRegex(OSError, "写入中断"):
                self.store.fork(self.ids[2])
        self.assertEqual(list(self.root.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), self.before)

    async def test_fork_then_prompt_saves_once_in_new_file_and_preserves_model(self):
        requests = []

        async def model(history):
            requests.append(deepcopy(history))
            return text("assistant", "可以。")

        session = AgentSession(model, {}, system_prompt="简答", initial_store=self.store)
        session.steer("旧引导")
        session.follow_up("旧任务")
        new_path = session.fork(self.ids[2])
        self.assertEqual(requests, [])
        self.assertIs(session.model, model)
        self.assertEqual(session.leaf_id, self.ids[1])
        self.assertEqual(session.messages, [text("system", "简答"), *self.common])
        result = await session.prompt("可以追加吗？")
        self.assertEqual(requests, [[text("system", "简答"), *self.common, text("user", "可以追加吗？")]])
        self.assertEqual(self.path.read_bytes(), self.before)
        self.assertEqual(SessionStore.open(new_path).get_messages(), result[1:])
        self.assertEqual(len(new_path.read_bytes().splitlines()), 5)
        info, = [item for item in SessionStore.list_sessions(self.root, cwd=self.root) if item.path == new_path]
        self.assertEqual(SessionStore.open_selected(info, cwd=self.root).get_messages(), result[1:])

    async def test_fork_before_first_message_is_independent_and_empty(self):
        session = AgentSession(AsyncMock(return_value=text("assistant", "好")), {},
                               initial_store=self.store, system_prompt="简答")
        target = session.fork(self.ids[0])
        self.assertIsNone(session.leaf_id)
        self.assertEqual(session.messages, [text("system", "简答")])
        self.assertEqual(SessionStore.open(target).get_messages(), [])
        self.assertEqual(len(SessionStore.list_sessions(self.root, cwd=self.root)), 1)
        await session.prompt("重新开始")
        self.assertEqual(len(SessionStore.list_sessions(self.root, cwd=self.root)), 2)
        self.assertEqual(self.path.read_bytes(), self.before)

    async def test_never_split_tool_pairs_or_replay_original_action(self):
        self.store.append_message({"role": "assistant", "content": [
            {"type": "tool_call", "id": "read-1", "name": "read", "arguments": {"path": "note.txt"}},
        ]})
        result_id = self.store.append_message({
            **text("tool_result", "蓝色"), "tool_call_id": "read-1", "tool_name": "read", "is_error": False,
        })
        answer_id = self.store.append_message(text("assistant", "看到了。"))
        read = AsyncMock()
        session = AgentSession(AsyncMock(return_value=text("assistant", "好")), {"read": read},
                               initial_store=self.store)
        with self.assertRaisesRegex(ValueError, "工具"):
            session.fork(result_id)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        self.assertEqual(session.leaf_id, answer_id)
        target = session.fork(answer_id)
        self.assertEqual(session.messages[-1]["tool_call_id"], "read-1")
        await session.prompt("继续")
        self.assertEqual(SessionStore.open(target).get_messages(), session.messages)
        read.assert_not_awaited()

    async def test_unknown_node_or_failed_write_keeps_original_history(self):
        session = AgentSession(AsyncMock(return_value=text("assistant", "继续")), {}, initial_store=self.store)
        with self.assertRaises(ValueError):
            session.fork("missing")
        with patch("water_agent.coding_agent.session.store._encode", side_effect=OSError("磁盘已满")):
            with self.assertRaisesRegex(OSError, "磁盘已满"):
                session.fork(self.ids[2])
        self.assertEqual(session.messages, self.common + self.right)
        self.assertEqual(session.leaf_id, self.ids[5])
        self.assertEqual(self.path.read_bytes(), self.before)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        await session.prompt("继续")
        self.assertEqual(SessionStore.open(self.path).get_messages(), session.messages)

    def test_only_retained_images_require_vision(self):
        image = {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="}
        image_id = self.store.append_message({"role": "user", "content": [image]})
        reply_id = self.store.append_message(text("assistant", "看到了"))
        self.store.branch(self.ids[1])
        resolve = Mock(side_effect=ValueError("模型不支持图片"))
        session = AgentSession(AsyncMock(), {}, initial_store=self.store, model_name="text", resolve_model=resolve)
        with self.assertRaisesRegex(ValueError, "图片"):
            session.fork(reply_id)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        self.assertEqual(session.leaf_id, self.ids[1])
        session.fork(image_id)
        self.assertFalse(session.requires_images)
        self.assertEqual(session.messages, self.common + self.right)

    async def test_interactive_menu_switches_to_new_file_without_submitting_choice(self):
        model = AsyncMock(return_value=text("assistant", "新回答"))
        session = AgentSession(model, {}, initial_store=self.store)
        output = await self.script(session, "/fork", "0", "错", "3", "新问题", "/exit")
        self.assertIn("不含", output)
        new_path, = set(self.root.glob("*.jsonl")) - {self.path}
        self.assertIn(new_path.name, output)
        self.assertEqual(model.await_count, 1)
        self.assertEqual(SessionStore.open(new_path).get_messages(), [
            *self.common, text("user", "新问题"), text("assistant", "新回答"),
        ])
        self.assertEqual(self.path.read_bytes(), self.before)

    async def test_cancel_or_empty_session_never_creates_file(self):
        model = AsyncMock()
        session = AgentSession(model, {}, initial_store=self.store)
        for choice in ["q", "", "/cancel", "/exit", None]:
            await self.script(session, "/fork", choice, "/exit")
        empty = AgentSession(model, {})
        self.assertIn("没有", await self.script(empty, "/fork", "/exit"))
        with self.assertRaises(RuntimeError):
            empty.fork("missing")
        self.assertEqual(list(self.root.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), self.before)
        model.assert_not_awaited()

    async def test_busy_session_refuses_fork_and_help_lists_command(self):
        started = asyncio.Event()

        async def pending(history):
            started.set()
            await asyncio.Event().wait()

        session = AgentSession(pending, {}, initial_store=self.store)
        task = asyncio.create_task(session.prompt("等待"))
        try:
            await asyncio.wait_for(started.wait(), 2)
            with self.assertRaises(RuntimeError):
                session.fork(self.ids[2])
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(list(self.root.iterdir()), [self.path])
        with redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            main(["--help"])
        self.assertIn("/fork", out.getvalue())


if __name__ == "__main__":
    unittest.main()
