import io
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.main import main
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def read_history():
    return [
        text("user", "读 note.txt"),
        {"role": "assistant", "stop_reason": "tool_use", "content": [
            {"type": "tool_call", "id": "read-1", "name": "read", "arguments": {"path": "note.txt"}},
        ]},
        {**text("tool_result", "蓝色"), "tool_call_id": "read-1", "tool_name": "read", "is_error": False},
        text("assistant", "已读。"),
    ]


class ResumeSessionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cwd = self.root / "项目"
        self.cwd.mkdir()
        self.logs = self.root / "logs"
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True))

    def save(self, name, history, *, mtime=100, cwd=None):
        path = self.logs / f"{name}.jsonl"
        store = SessionStore.create(path, cwd=cwd or self.cwd)
        for message in history:
            store.append_message(message)
        os.utime(path, (mtime, mtime))
        return path

    def invoke(self, *args, lines=""):
        reply = SimpleNamespace(content="蓝色。", tool_calls=None)
        choice = SimpleNamespace(message=reply, finish_reason="stop")
        create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock(),
        )
        self.factory = Mock(return_value=client)
        options = ["--cwd", str(self.cwd), "--session-dir", str(self.logs), "--model", "demo", "--no-tools", "-nc"]
        with (
            patch.object(sys, "stdin", io.StringIO(lines)),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            code = main([*options, *args], client_factory=self.factory)
        if self.factory.called:
            client.close.assert_awaited_once()
        self.requests = [c.kwargs["messages"] for c in create.await_args_list]
        return code, out.getvalue(), err.getvalue()

    def test_list_sorted_scoped_and_safe_for_terminal(self):
        self.assertEqual(SessionStore.list_sessions(self.logs, cwd=self.cwd), [])
        self.assertFalse(self.logs.exists())
        old = self.save("b", read_history())
        recent = self.save("a", [text("user", "修复\n测试\t\x1b[31m" + "长" * 200)], mtime=200)
        self.save("foreign", [text("user", "外部项目")], mtime=300, cwd=self.root)
        self.save("empty", [], mtime=400)
        (self.logs / "invalid.jsonl").write_bytes(b"broken\n")
        with patch.object(SessionStore, "open", side_effect=AssertionError("列表不应加载完整会话")):
            items = SessionStore.list_sessions(str(self.logs), cwd=str(self.cwd))
        self.assertEqual([item.path for item in items], [recent, old])
        self.assertGreater(items[0].modified, items[1].modified)
        self.assertTrue(items[0].preview.startswith("修复 测试"))
        self.assertTrue(items[0].preview.isprintable())
        self.assertLessEqual(len(items[0].preview), 60)
        self.assertEqual(items[1].preview, "读 note.txt")

    def test_preview_finds_first_user_and_large_attachment_does_not_hide_session(self):
        self.save("started", [text("assistant", "欢迎"), text("user", "读文件")], mtime=200)
        image = {"type": "image", "mime_type": "image/png", "data": "A" * 100000}
        self.save("large", [{"role": "user", "content": [image]}])
        first, second = SessionStore.list_sessions(self.logs, cwd=self.cwd)
        self.assertEqual(first.preview, "读文件")
        self.assertNotIn("AAAA", second.preview)
        self.assertTrue(second.preview)
        restored = SessionStore.open_selected(second, cwd=self.cwd)
        self.assertEqual(restored.get_messages()[0]["content"], [image])

    def test_number_selects_older_history_and_stdout_contains_only_reply(self):
        old = self.save("b", read_history())
        recent = self.save("a", [text("user", "修复测试")], mtime=200)
        before = recent.read_bytes()
        prefix = old.read_bytes()
        with patch("water_agent.agent.loop.execute_tool_call") as execute:
            code, out, menu = self.invoke("--resume", "什么颜色？", lines="0\nabc\n3\n2\n")
            execute.assert_not_called()
        self.assertEqual((code, out), (0, "蓝色。\n"))
        self.assertLess(menu.index("修复测试"), menu.index("读 note.txt"))
        self.assertNotIn("蓝色", menu)
        request, = self.requests
        self.assertEqual([m["role"] for m in request], ["user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(request[2], {"role": "tool", "content": "蓝色", "tool_call_id": "read-1"})
        self.assertEqual(request[-1]["content"], "什么颜色？")
        self.assertTrue(old.read_bytes().startswith(prefix))
        self.assertEqual(len(SessionStore.open(old).get_messages()), 6)
        self.assertEqual(recent.read_bytes(), before)
        self.assertEqual(len(list(self.logs.glob("*.jsonl"))), 2)

    def test_short_flag_enters_interactive_then_new_detaches_the_session(self):
        old = self.save("old", read_history())
        code, _, _ = self.invoke("-r", "--no-stream", lines="1\n什么颜色？\n/new\n你好\n/exit\n")
        self.assertEqual(code, 0)
        first, second = self.requests
        self.assertEqual(first[0]["content"], "读 note.txt")
        self.assertEqual(second, [{"role": "user", "content": "你好"}])
        self.assertEqual(len(SessionStore.open(old).get_messages()), 6)
        new, = set(self.logs.glob("*.jsonl")) - {old}
        self.assertEqual(len(SessionStore.open(new).get_messages()), 2)

    def test_empty_list_exits_before_client_creation(self):
        code, out, err = self.invoke("--resume")
        self.assertEqual((code, out), (0, ""))
        self.assertIn("会话", err)
        self.factory.assert_not_called()
        self.assertFalse(self.logs.exists())

    def test_cancel_blank_q_eof_or_interrupt_preserves_file(self):
        path = self.save("old", read_history())
        before = path.read_bytes()
        for lines in ["\n", "q\n", ""]:
            with self.subTest(lines=lines):
                code, out, _ = self.invoke("--resume", "继续", lines=lines)
                self.assertEqual((code, out), (0, ""))
                self.factory.assert_not_called()
        with patch("builtins.input", side_effect=KeyboardInterrupt):
            self.assertEqual(self.invoke("--resume", "--interactive")[0], 0)
            self.factory.assert_not_called()
        self.assertEqual(path.read_bytes(), before)

    def test_selection_uses_snapshot_even_if_order_changes(self):
        old = self.save("old", read_history())
        other = self.save("recent", [text("user", "另一条")], mtime=200)
        items = SessionStore.list_sessions(self.logs, cwd=self.cwd)
        os.utime(old, (300, 300))
        self.assertEqual(SessionStore.open_selected(items[1], cwd=self.cwd).get_messages(), read_history())
        self.assertEqual(SessionStore.open(other).get_messages(), [text("user", "另一条")])

    def test_replaced_file_or_different_workspace_is_rejected(self):
        path = self.save("old", read_history())
        item, = SessionStore.list_sessions(self.logs, cwd=self.cwd)
        with self.assertRaises(ValueError):
            SessionStore.open_selected(item, cwd=self.root)
        path.unlink()
        self.save("old", [text("user", "另一条")])
        with self.assertRaises(ValueError):
            SessionStore.open_selected(item, cwd=self.cwd)

    def test_broken_middle_tool_pair_fails_only_if_selected(self):
        broken = self.save("broken", [*read_history()[:2], text("user", "继续")], mtime=200)
        good = self.save("good", read_history())
        before = broken.read_bytes()
        code, _, err = self.invoke("--resume", "继续", lines="1\n")
        self.assertEqual(code, 1)
        self.assertIn("工具", err)
        self.factory.assert_not_called()
        self.assertEqual(self.invoke("--resume", "继续", lines="2\n")[0], 0)
        self.assertEqual(broken.read_bytes(), before)
        self.assertEqual(len(SessionStore.open(good).get_messages()), 6)

    def test_incompatible_flags_are_rejected(self):
        for flag in ("--continue", "--no-session"):
            factory = Mock()
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
                main(["--resume", flag, "你好"], client_factory=factory)
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("--resume", err.getvalue())
            self.assertIn(flag, err.getvalue())
            factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
