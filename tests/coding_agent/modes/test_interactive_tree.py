import asyncio
import io
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.main import main
from water_agent.coding_agent.modes.interactive import run_interactive
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def node(entry_id, message, *children):
    return {"entry": {"id": entry_id, "message": message}, "children": list(children)}


class TreeDisplayTests(unittest.TestCase):
    def test_tool_preview_distinguishes_legacy_and_interrupted_results(self):
        from water_agent.coding_agent.session.tree import build_tree_rows

        base = {**text("tool_result", "原文"), "tool_name": "read", "tool_call_id": "r"}
        for fields, label in [
            ({}, "结果未知"), ({"is_error": False}, "完成"), ({"is_error": True}, "失败"),
            ({"is_error": True, "is_synthetic": True, "status": "unknown"}, "结果未知"),
            ({"is_error": True, "is_synthetic": True, "status": "skipped"}, "已跳过"),
        ]:
            with self.subTest(fields=fields):
                rows = build_tree_rows([node("r", {**base, **fields})], None)
                self.assertEqual(rows, [("r", f"1. 工具：read（{label}）")])

    def test_depth_first_order_connectors_and_single_line_previews(self):
        from water_agent.coding_agent.session.tree import build_tree_rows

        self.assertEqual(build_tree_rows([], None), [])
        user = text("user", "你好")
        self.assertEqual(build_tree_rows([node("m1", user)], "m1"), [("m1", "1. 用户：你好 ← 当前")])
        call = {"role": "assistant", "content": [
            {"type": "tool_call", "id": "read-1", "name": "read", "arguments": {"path": "secret-path"}},
        ]}
        result = {**text("tool_result", "secret-output"), "tool_name": "read", "is_error": False}
        image = {"role": "user", "content": [{"type": "image", "data": "secret-base64"}]}
        first = node("m3", call, node("m4", result))
        second = node("m5", image, node("m6", text("assistant", "答复\n\x1b[31m" + "长" * 200)))
        tree = [node("m1", user, node("m2", text("assistant", "你好"), first, second))]
        rows = build_tree_rows(tree, "m6")
        self.assertEqual([i for i, _ in rows], [f"m{i}" for i in range(1, 7)])
        lines = [line for _, line in rows]
        self.assertIn("├", lines[2])
        self.assertIn("└", lines[4])
        self.assertIn("read", lines[2])
        self.assertIn("read", lines[3])
        self.assertIn("图片", lines[4])
        self.assertIn("当前", lines[5])
        self.assertNotIn("secret", "".join(lines))
        self.assertTrue(all(line.isprintable() and len(line) < 100 for line in lines))

    def test_linear_history_has_bounded_width_without_recursion(self):
        from water_agent.coding_agent.session.tree import build_tree_rows

        tree = []
        for i in reversed(range(1200)):
            tree = [node(str(i), text("assistant", "好"), *tree)]
        rows = build_tree_rows(tree, "1199")
        self.assertEqual(len(rows), 1200)
        self.assertLess(max(len(line) for _, line in rows), 40)

    def test_help_lists_tree_command(self):
        with redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as raised:
            main(["--help"])
        self.assertEqual(raised.exception.code, 0)
        self.assertIn("/tree", out.getvalue())

    def test_cli_resume_then_branch_sends_only_selected_history(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "sessions" / "demo.jsonl"
        store = SessionStore.create(path, cwd=root)
        store.append_message(text("user", "怎么保存？"))
        base = store.append_message(text("assistant", "用 JSONL。"))
        store.append_message(text("user", "继续讲"))
        old_tip = store.append_message(text("assistant", "每行一条。"))
        reply = SimpleNamespace(content="用 SQLite。", tool_calls=None)
        choice = SimpleNamespace(message=reply, finish_reason="stop")
        create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock(),
        )
        with (
            patch.object(Path, "home", return_value=root),
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True),
            patch.object(sys, "stdin", io.StringIO("1\n/tree\n2\n换个方案\n/tree\nq\n/exit\n")),
            redirect_stdout(io.StringIO()) as output,
            redirect_stderr(io.StringIO()),
        ):
            status = main([
                "--model", "demo", "--cwd", str(root), "--session-dir", "sessions",
                "--resume", "--no-stream", "--no-tools", "-nc",
            ], client_factory=Mock(return_value=client))
        self.assertEqual(status, 0)
        create.assert_awaited_once()
        client.close.assert_awaited_once()
        self.assertEqual(create.await_args.kwargs["messages"], [
            {"role": "user", "content": "怎么保存？"},
            {"role": "assistant", "content": "用 JSONL。"},
            {"role": "user", "content": "换个方案"},
        ])
        self.assertIn("用 SQLite。 ← 当前", output.getvalue())
        reopened = SessionStore.open(path)
        self.assertEqual(reopened.get_branch()[-2]["parent_id"], base)
        self.assertEqual(reopened.get_branch(old_tip)[-1]["message"], text("assistant", "每行一条。"))


class InteractiveTreeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.path = root / "demo.jsonl"
        self.store = SessionStore.create(self.path, cwd=root)
        self.history = [text("user", "怎么保存？"), text("assistant", "用 JSONL。"),
                        text("user", "继续讲"), text("assistant", "每行一条。")]
        self.ids = [self.store.append_message(message) for message in self.history]
        self.lines = []

    async def run_script(self, session, *commands):
        choices = iter(commands)

        def read(prompt):
            value = next(choices, None)
            if value is None:
                raise EOFError
            if value == "<Ctrl+C>":
                raise KeyboardInterrupt
            return value

        await asyncio.wait_for(run_interactive(session, read_line=read, write_line=self.lines.append), timeout=3)

    async def test_switch_answer_and_return_without_sending_menu_input(self):
        requests = []

        async def model(history):
            requests.append(deepcopy(history))
            return text("assistant", "用 SQLite。")

        session = AgentSession(model, {}, system_prompt="简答", initial_store=self.store)
        await self.run_script(session, "/tree", "0", "错", "99", "2", "换个方案", "/tree", "4", "/exit")
        self.assertEqual(requests, [[text("system", "简答"), *self.history[:2], text("user", "换个方案")]])
        self.assertEqual(session.messages, [text("system", "简答"), *self.history])
        restored = SessionStore.open(self.path)
        self.assertEqual(restored.leaf_id, self.ids[3])
        branches = restored.get_tree()[0]["children"][0]["children"]
        self.assertEqual([b["entry"]["message"] for b in branches],
                         [self.history[2], text("user", "换个方案")])
        self.assertIn("编号", "".join(self.lines))

    async def test_cancel_exit_and_current_selection_do_not_write(self):
        model = AsyncMock()
        session = AgentSession(model, {}, initial_store=self.store)
        before = self.path.read_bytes()
        for action in ["", "q", "/cancel", "<Ctrl+C>", "4"]:
            await self.run_script(session, "/tree", action, "/model", "/exit")
            self.assertIn("当前模型", self.lines[-1])
        await self.run_script(session, "/tree", "/exit", "不能发给模型")
        await self.run_script(session, "/tree")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(session.leaf_id, self.ids[3])
        model.assert_not_awaited()

    async def test_empty_tree_and_similar_prefix_keep_normal_input(self):
        factory = Mock()
        model = AsyncMock(return_value=text("assistant", "解释"))
        session = AgentSession(model, {})
        await self.run_script(session, "/tree", "/tree 是什么？", "/exit")
        self.assertIn("没有", self.lines[0])
        self.assertEqual(model.await_args.args[0][0], text("user", "/tree 是什么？"))
        empty = AgentSession(model, {}, store_factory=factory)
        await self.run_script(empty, "/tree", "/exit")
        factory.assert_not_called()

    async def test_invalid_tool_position_shows_error_and_keeps_old_branch(self):
        self.store.append_message({"role": "assistant", "content": [
            {"type": "tool_call", "id": "r", "name": "read", "arguments": {}},
        ]})
        self.store.append_message({**text("tool_result", "蓝色"), "tool_name": "read", "tool_call_id": "r"})
        tip = self.store.append_message(text("assistant", "已读"))
        model = AsyncMock()
        session = AgentSession(model, {}, initial_store=self.store)
        before = self.path.read_bytes()
        await self.run_script(session, "/tree", "5", "/exit")
        self.assertTrue(any("工具" in line and "缺少" in line for line in self.lines))
        self.assertEqual(session.leaf_id, tip)
        self.assertEqual(self.path.read_bytes(), before)
        model.assert_not_awaited()

    async def test_streaming_busy_rejects_tree_then_allows_it_with_one_reader(self):
        started = asyncio.Event()
        prompts = []
        readers = 0
        commands = iter(["等待", "/tree", "/cancel", "/tree", "2", "/exit"])

        async def model(history, *, on_text_delta):
            on_text_delta("正在处理")
            started.set()
            await asyncio.Event().wait()

        async def read(prompt):
            nonlocal readers
            readers += 1
            try:
                self.assertEqual(readers, 1)
                if prompts:
                    await started.wait()
                prompts.append(prompt)
                value = next(commands, None)
                if value is None:
                    raise EOFError
                return value
            finally:
                readers -= 1

        session = AgentSession(model, {}, initial_store=self.store)
        await asyncio.wait_for(run_interactive(
            session, read_line=read, write_line=self.lines.append, write_chunk=self.lines.append,
        ), timeout=3)
        self.assertEqual(session.leaf_id, self.ids[1])
        self.assertTrue(any("等待" in line and "/cancel" in line for line in self.lines))
        self.assertEqual(sum("编号" in p for p in prompts), 1)
        self.assertEqual(readers, 0)


if __name__ == "__main__":
    unittest.main()
