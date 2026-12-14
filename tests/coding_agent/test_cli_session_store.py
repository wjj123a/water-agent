import io
import json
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


def reply(text):
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


async def stream(*chunks):
    for chunk in chunks:
        delta = SimpleNamespace(content=chunk, tool_calls=None)
        yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)])
    delta = SimpleNamespace(content=None, tool_calls=None)
    yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")])


def texts(path):
    messages = SessionStore.open(path).get_messages()
    return [message["content"][0]["text"] for message in messages]


class CliSessionStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.home = self.root / "home"
        self.home.mkdir()
        self.sessions = self.home / ".water_agent" / "sessions"
        self.cwd = self.root / "one" / "项目"
        self.cwd.mkdir(parents=True)
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True))

    def invoke(self, *args, responses, lines="", cwd=None):
        create = AsyncMock(side_effect=responses)
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock(),
        )
        options = ["--cwd", str(cwd or self.cwd), "--model", "demo", "--no-tools", "-nc"]
        with (
            patch.object(sys, "stdin", io.StringIO(lines)),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            status = main([*options, *args], client_factory=Mock(return_value=client))
        client.close.assert_awaited_once()
        return status, out.getvalue(), err.getvalue()

    def test_single_prompt_defaults_to_user_directory_and_keeps_stdout_clean(self):
        result = self.invoke("你好", "--system-prompt", "简答", responses=[reply("你好呀")])
        self.assertEqual(result, (0, "你好呀\n", ""))
        files = list(self.sessions.glob("*/*.jsonl"))
        self.assertEqual(len(files), 1)
        path = files[0]
        self.assertEqual(texts(path), ["你好", "你好呀"])
        raw = path.read_text(encoding="utf-8")
        self.assertEqual(json.loads(raw.splitlines()[0])["cwd"], str(self.cwd.resolve()))
        self.assertNotIn("test-only", raw)
        self.assertNotIn("简答", raw)
        self.assertEqual(list(self.cwd.iterdir()), [])

    def test_same_workspace_reuses_directory_and_same_name_elsewhere_is_isolated(self):
        other = self.root / "two" / self.cwd.name
        other.mkdir(parents=True)
        for question, workspace in [("甲", self.cwd), ("乙", self.cwd), ("丙", other)]:
            status, _, _ = self.invoke(question, cwd=workspace, responses=[reply("好")])
            self.assertEqual(status, 0)
        paths = {texts(p)[0]: p for p in self.sessions.glob("*/*.jsonl")}
        self.assertEqual(set(paths), {"甲", "乙", "丙"})
        self.assertEqual(paths["甲"].parent, paths["乙"].parent)
        self.assertNotEqual(paths["甲"].parent, paths["丙"].parent)

    def test_interactive_streaming_reuses_file_until_new_and_uses_relative_directory(self):
        status, out, err = self.invoke(
            "--interactive", "--session-dir", "logs",
            lines="你好\n什么颜色？\n/new\n再见\n/exit\n",
            responses=[stream("你", "好呀"), stream("蓝色。"), stream("再见。")],
        )
        self.assertEqual((status, err), (0, ""))
        self.assertIn("你好呀", out)
        self.assertNotIn(".jsonl", out)
        files = (self.cwd / "logs").glob("*.jsonl")
        self.assertCountEqual([texts(p) for p in files], [
            ["你好", "你好呀", "什么颜色？", "蓝色。"], ["再见", "再见。"],
        ])
        self.assertFalse(self.sessions.exists())

    def test_absolute_directory_is_used_directly(self):
        target = self.root / "指定目录"
        result = self.invoke("--session-dir", str(target), "你好", responses=[reply("好")])
        self.assertEqual(result, (0, "好\n", ""))
        self.assertEqual([texts(p) for p in target.glob("*.jsonl")], [["你好", "好"]])
        self.assertFalse(self.sessions.exists())

    def test_no_session_disables_persistence_in_both_modes(self):
        with patch.object(SessionStore, "create") as create:
            self.assertEqual(self.invoke("--no-session", "你好", responses=[reply("好")]), (0, "好\n", ""))
            status, out, _ = self.invoke(
                "--no-session", "--interactive", "--no-stream",
                lines="你好\n/exit\n", responses=[reply("完成")],
            )
            self.assertEqual(status, 0)
            self.assertIn("完成", out)
            create.assert_not_called()
        self.assertFalse(self.sessions.exists())

    def test_idle_interactive_exit_does_not_create_directory(self):
        target = self.root / "empty"
        status, _, _ = self.invoke(
            "--interactive", "--session-dir", str(target), responses=[],
            lines="/new\n/model\n/exit\n",
        )
        self.assertEqual(status, 0)
        self.assertFalse(target.exists())

    def test_conflicting_options_fail_before_client_creation(self):
        factory = Mock()
        with redirect_stdout(io.StringIO()) as help_text, self.assertRaises(SystemExit) as help_exit:
            main(["--help"], client_factory=factory)
        self.assertEqual(help_exit.exception.code, 0)
        self.assertIn("--no-session", help_text.getvalue())
        self.assertIn("--session-dir", help_text.getvalue())
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as raised:
            main(["--no-session", "--session-dir", "logs", "你好"], client_factory=factory)
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--no-session", err.getvalue())
        self.assertIn("--session-dir", err.getvalue())
        factory.assert_not_called()

    def test_save_error_is_reported_without_fallback_or_overwrite(self):
        target = self.root / "occupied"
        target.write_text("保留", encoding="utf-8")
        status, out, err = self.invoke("--session-dir", str(target), "你好", responses=[reply("好")])
        self.assertEqual((status, out), (1, ""))
        self.assertIn("occupied", err)
        self.assertEqual(target.read_text(encoding="utf-8"), "保留")
        self.assertFalse(self.sessions.exists())


if __name__ == "__main__":
    unittest.main()
