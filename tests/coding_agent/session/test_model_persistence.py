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
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


class ModelPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.home = self.root / "home"
        self.logs = self.root / "sessions"
        self.path = self.logs / "original.jsonl"
        self.settings = self.home / ".water_agent" / "settings.json"
        self.settings.parent.mkdir(parents=True)
        self.settings.write_text(json.dumps({
            "model_name": "small", "model_inputs": {"large": ["text"], "vision": ["text", "image"]},
        }), encoding="utf-8")
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True))

    def invoke(self, *args, lines=""):
        choice = SimpleNamespace(message=SimpleNamespace(content="你好呀", tool_calls=None), finish_reason="stop")
        create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        self.factory = Mock(return_value=client)
        options = ["--cwd", str(self.root), "-nc", "--no-tools", "--no-stream"]
        if "--no-session" not in args:
            options.extend(["--session-dir", str(self.logs)])
        with (
            patch.object(sys, "stdin", io.StringIO(lines)),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            code = main([*options, *args], client_factory=self.factory)
        if self.factory.called:
            client.close.assert_awaited_once()
        self.requests = [c.kwargs for c in create.await_args_list]
        return code, out.getvalue(), err.getvalue()

    def test_model_change_is_metadata_and_not_a_message_or_parent(self):
        store = SessionStore.create(self.path, cwd=self.root)
        self.assertIsNone(store.model_name)
        store.append_model_change("small")
        self.assertIsNone(store.leaf_id)
        self.assertEqual(SessionStore.list_sessions(self.logs, cwd=self.root), [])
        first = store.append_message(text("user", "你好"))
        store.append_model_change("large")
        before = self.path.read_bytes()
        store.append_model_change("large")
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(store.leaf_id, first)
        store.append_message(text("assistant", "你好呀"))
        restored = SessionStore.open(self.path)
        self.assertEqual(restored.model_name, "large")
        self.assertEqual(restored.get_branch()[-1]["parent_id"], first)
        self.assertEqual(restored.get_messages(), [text("user", "你好"), text("assistant", "你好呀")])
        self.assertEqual(len(restored.get_tree()[0]["children"]), 1)
        info, = SessionStore.list_sessions(self.logs, cwd=self.root)
        self.assertEqual(info.preview, "你好")

    def test_switch_then_exit_continue_and_resume(self):
        settings = self.settings.read_bytes()
        code, _, err = self.invoke("--interactive", lines="你好\n/model large\n/exit\n")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.requests[0]["model"], "small")
        path, = self.logs.glob("*.jsonl")
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        self.assertEqual([r["type"] for r in rows], ["session", "model_change", "message", "message", "model_change"])
        self.assertEqual(set(rows[-1]), {"id", "timestamp", "type", "model_name"})
        self.assertEqual(rows[-1]["model_name"], "large")
        self.assertNotIn("test-only", path.read_text(encoding="utf-8"))
        code, _, err = self.invoke("--continue", "继续")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.requests, [{"model": "large", "messages": [
            {"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好呀"},
            {"role": "user", "content": "继续"},
        ]}])
        self.assertEqual(len(path.read_bytes().splitlines()), 7)
        code, out, _ = self.invoke("--resume", lines="1\n/model\n/model small\n再问\n/exit\n")
        self.assertEqual(code, 0)
        self.assertIn("当前模型：large", out)
        self.assertEqual(self.requests[0]["model"], "small")
        self.assertEqual(SessionStore.open(path).model_name, "small")
        self.assertEqual(self.settings.read_bytes(), settings)

    def test_explicit_override_is_saved_only_after_prompt(self):
        self.invoke("--interactive", lines="你好\n/model large\n/exit\n")
        path, = self.logs.glob("*.jsonl")
        before = path.read_bytes()
        code, out, _ = self.invoke("-c", "--model", "small", "--interactive", lines="/model\n/exit\n")
        self.assertEqual(code, 0)
        self.assertIn("当前模型：small", out)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.invoke("-c", "--model", "small", "继续")[0], 0)
        self.assertEqual(self.requests[0]["model"], "small")
        self.assertEqual(SessionStore.open(path).model_name, "small")

    def test_old_file_defaults_and_unavailable_model_requires_explicit_selection(self):
        store = SessionStore.create(self.path, cwd=self.root)
        store.append_message(text("user", "以前的记录"))
        self.assertEqual(self.invoke("-c", "继续")[0], 0)
        self.assertEqual(self.requests[0]["model"], "small")
        SessionStore.open(self.path).append_model_change("retired")
        before = self.path.read_bytes()
        code, _, err = self.invoke("-c", "继续")
        self.assertEqual(code, 1)
        self.assertIn("--model", err)
        self.factory.assert_not_called()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.invoke("-c", "--model", "large", "继续")[0], 0)
        self.assertEqual(self.requests[0]["model"], "large")

    def test_no_session_and_switch_without_prompt_leave_no_files(self):
        self.assertEqual(self.invoke("--interactive", lines="/model large\n/exit\n")[0], 0)
        self.assertEqual(self.invoke("--interactive", "--no-session", lines="/model large\n你好\n/exit\n")[0], 0)
        self.assertEqual(self.requests[0]["model"], "large")
        self.assertFalse(self.logs.exists())

    def test_new_tree_and_fork_keep_active_model(self):
        code, _, err = self.invoke("--interactive", lines=(
            "你好\n/model large\n再问\n/tree\n2\n/fork\n3\n副本提问\n/new\n新会话\n/exit\n"
        ))
        self.assertEqual((code, err), (0, ""))
        paths = list(self.logs.glob("*.jsonl"))
        self.assertEqual(len(paths), 3)
        self.assertEqual([r["model"] for r in self.requests], ["small", "large", "large", "large"])
        self.assertEqual([SessionStore.open(p).model_name for p in paths], ["large"] * 3)
        fork, = [i for i in SessionStore.list_sessions(self.logs, cwd=self.root) if i.is_fork]
        self.assertEqual([m["content"][0]["text"] for m in SessionStore.open(fork.path).get_messages()],
                         ["你好", "你好呀", "副本提问", "你好呀"])

    def test_failed_switch_keeps_previous_adapter_and_history(self):
        store = SessionStore.create(self.path, cwd=self.root)
        store.append_model_change("small")
        store.append_message(text("user", "你好"))
        before = self.path.read_bytes()
        old_model = AsyncMock()
        resolve = Mock(return_value=AsyncMock())
        session = AgentSession(old_model, {}, model_name="small", resolve_model=resolve, initial_store=store)
        with patch.object(store, "_write_row", side_effect=OSError("磁盘已满")):
            with self.assertRaisesRegex(OSError, "磁盘已满"):
                session.set_model("large")
        self.assertIs(session.model, old_model)
        self.assertEqual((session.model_name, store.model_name), ("small", "small"))
        self.assertEqual(self.path.read_bytes(), before)

    def test_interactive_save_error_reports_failure_and_can_continue(self):
        store = SessionStore.create(self.path, cwd=self.root)
        store.append_model_change("small")
        first = store.append_message(text("user", "你好"))
        write = SessionStore._write_row

        def fail_change(instance, row):
            if row["type"] == "model_change":
                raise OSError("磁盘已满")
            write(instance, row)

        with patch.object(SessionStore, "_write_row", fail_change):
            code, out, err = self.invoke("-c", "--interactive", lines="/model large\n/model\n继续\n/exit\n")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("磁盘已满", out)
        self.assertIn("当前模型：small", out)
        self.assertEqual(self.requests[0]["model"], "small")
        restored = SessionStore.open(self.path)
        self.assertEqual(restored.model_name, "small")
        self.assertEqual(restored.get_branch()[1]["parent_id"], first)

    def test_fork_before_root_with_model_is_hidden_until_first_message(self):
        store = SessionStore.create(self.path, cwd=self.root)
        store.append_model_change("small")
        first = store.append_message(text("user", "你好"))
        store.append_model_change("large")
        fork = store.fork(first)
        self.assertEqual(SessionStore.open(fork.path).model_name, "large")
        self.assertEqual([i.path for i in SessionStore.list_sessions(self.logs, cwd=self.root)], [self.path])
        fork.append_message(text("user", "新提问"))
        previews = {i.path: i.preview for i in SessionStore.list_sessions(self.logs, cwd=self.root)}
        self.assertEqual(previews[fork.path], "新提问")
        self.assertEqual(SessionStore.open(fork.path).get_messages(), [text("user", "新提问")])

    def test_image_history_rejects_switch_and_incompatible_startup_override(self):
        store = SessionStore.create(self.path, cwd=self.root)
        store.append_model_change("vision")
        image = {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="}
        store.append_message({"role": "user", "content": [image]})
        before = self.path.read_bytes()
        code, out, _ = self.invoke("-c", "--interactive", lines="/model small\n/model\n/exit\n")
        self.assertEqual(code, 0)
        self.assertIn("图片", out)
        self.assertIn("当前模型：vision", out)
        code, _, err = self.invoke("-c", "--model", "small", "继续")
        self.assertEqual(code, 1)
        self.assertIn("图片", err)
        self.assertEqual(self.requests, [])
        self.assertEqual(before, self.path.read_bytes())

    def test_invalid_model_record_reports_line_and_preserves_file(self):
        store = SessionStore.create(self.path, cwd=self.root)
        for bad in ("", "  ", "bad\nname", 123, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                store.append_model_change(bad)
        store.append_message(text("user", "测试"))
        store.append_model_change("large")
        rows = self.path.read_bytes().splitlines()
        bad_row = {**json.loads(rows[-1]), "model_name": " "}
        damaged = b"\n".join([*rows[:-1], json.dumps(bad_row).encode()]) + b"\n"
        self.path.write_bytes(damaged)
        with self.assertRaisesRegex(ValueError, "第 3 行"):
            SessionStore.open(self.path)
        self.assertEqual(self.path.read_bytes(), damaged)


if __name__ == "__main__":
    unittest.main()
