import asyncio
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


def read_history():
    return [
        text("user", "读 note.txt"),
        {"role": "assistant", "stop_reason": "tool_use", "content": [
            {"type": "tool_call", "id": "read-1", "name": "read", "arguments": {"path": "note.txt"}},
        ]},
        {**text("tool_result", "蓝色"), "tool_call_id": "read-1", "tool_name": "read", "is_error": False},
        {**text("assistant", "蓝色。"), "stop_reason": "stop"},
    ]


class ContinueSessionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cwd = self.root / "项目"
        self.cwd.mkdir()
        self.logs = self.root / "logs"
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True))

    def save(self, name, history, *, cwd=None, mtime=100):
        path = self.logs / f"{name}.jsonl"
        store = SessionStore.create(path, cwd=cwd or self.cwd)
        for message in history:
            store.append_message(message)
        os.utime(path, (mtime, mtime))
        return path

    def invoke(self, *args, lines="", default_dir=False):
        reply = SimpleNamespace(content="蓝色。", tool_calls=None)
        response = SimpleNamespace(choices=[SimpleNamespace(message=reply, finish_reason="stop")])
        create = AsyncMock(return_value=response)
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock(),
        )
        factory = Mock(return_value=client)
        options = ["--model", "demo", "--cwd", str(self.cwd), "--no-tools", "-nc"]
        if not default_dir:
            options.extend(["--session-dir", str(self.logs)])
        with (
            patch.object(sys, "stdin", io.StringIO(lines)),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            code = main([*options, *args], client_factory=factory)
        if factory.called:
            client.close.assert_awaited_once()
        return code, out.getvalue(), err.getvalue(), [c.kwargs["messages"] for c in create.await_args_list]

    def test_discovery_filters_by_workspace_then_uses_mtime_and_name(self):
        self.assertIsNone(SessionStore.open_recent(self.logs, cwd=self.cwd))
        self.assertFalse(self.logs.exists())
        self.save("z", [text("user", "较旧")], mtime=100)
        self.save("a", [text("user", "同一时间")], mtime=200)
        expected = [text("user", "本项目"), text("assistant", "收到")]
        self.save("b", expected, mtime=200)
        other = self.root / "另一个项目"
        other.mkdir()
        self.save("foreign", [text("user", "其他项目")], cwd=other, mtime=300)
        self.save("empty", [], mtime=400)
        (self.logs / "invalid.jsonl").write_bytes(b"not json\n")
        (self.logs / "nested.jsonl").mkdir()
        recent = SessionStore.open_recent(str(self.logs), cwd=str(self.cwd))
        self.assertEqual(recent.get_messages(), expected)

    def test_no_matching_history_defaults_to_new_session(self):
        other = self.save("other", [text("user", "其他项目")], cwd=self.root)
        before = other.read_bytes()
        code, _, err, requests = self.invoke("--continue", "你好")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(requests, [[{"role": "user", "content": "你好"}]])
        self.assertEqual(other.read_bytes(), before)
        self.assertEqual(len(list(self.logs.glob("*.jsonl"))), 2)

    def test_default_directory_continues_only_when_requested(self):
        for args in [("读过吗",), ("-c", "什么颜色？"), ("新问题",)]:
            code, _, err, requests = self.invoke(*args, default_dir=True)
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(len(requests[0]), 3 if "-c" in args else 1)
        paths = (self.root / ".water_agent" / "sessions").glob("*/*.jsonl")
        self.assertEqual(sorted(len(SessionStore.open(p).get_messages()) for p in paths), [2, 4])

    def test_continue_submits_tool_history_once_without_replaying_it(self):
        history = read_history()
        path = self.save("read", history)
        before = path.read_bytes()
        with patch("water_agent.agent.loop.execute_tool_call") as execute:
            code, out, err, requests = self.invoke("--continue", "--system-prompt", "简答", "什么颜色？")
            execute.assert_not_called()
        self.assertEqual((code, out, err), (0, "蓝色。\n", ""))
        request, = requests
        self.assertEqual([m["role"] for m in request], ["system", "user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(request[0]["content"], "简答")
        call, = request[2]["tool_calls"]
        self.assertEqual(call["id"], "read-1")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "note.txt"})
        self.assertEqual(request[3], {"role": "tool", "tool_call_id": "read-1", "content": "蓝色"})
        self.assertEqual(request[-1]["content"], "什么颜色？")
        self.assertEqual(list(self.logs.glob("*.jsonl")), [path])
        self.assertTrue(path.read_bytes().startswith(before))
        self.assertEqual(SessionStore.open(path).get_messages(), [*history, text("user", "什么颜色？"), history[-1]])

    def test_interactive_exit_is_read_only_and_new_detaches_old_store(self):
        path = self.save("old", read_history())
        before = path.read_bytes()
        options = ("--interactive", "--no-stream", "-c")
        code, _, _, requests = self.invoke(*options, lines="/exit\n")
        self.assertEqual((code, requests), (0, []))
        self.assertEqual(path.read_bytes(), before)
        code, _, err, requests = self.invoke(*options, lines="什么颜色？\n/new\n你好\n/exit\n")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(requests[0]), 5)
        self.assertEqual(requests[1], [{"role": "user", "content": "你好"}])
        self.assertEqual(len(SessionStore.open(path).get_messages()), 6)
        new_path, = set(self.logs.glob("*.jsonl")) - {path}
        self.assertEqual(SessionStore.open(new_path).get_messages()[0], text("user", "你好"))

    def test_initial_store_can_append_without_new_store_factory(self):
        path = self.save("old", read_history())
        model = AsyncMock(return_value=text("assistant", "答案"))
        session = AgentSession(model, {}, initial_store=SessionStore.open(path))
        history = asyncio.run(session.prompt("继续"))
        self.assertEqual(len(history), 6)
        self.assertEqual(SessionStore.open(path).get_messages(), history)

    def test_corrupt_matching_body_does_not_silently_resume_an_older_file(self):
        self.save("older", read_history())
        path = self.save("recent", read_history(), mtime=200)
        with path.open("ab") as f:
            f.write(b'{"type":')
        before = path.read_bytes()
        code, _, err, requests = self.invoke("-c", "继续")
        self.assertEqual((code, requests), (1, []))
        self.assertIn(path.name, err)
        self.assertIn("第 6 行", err)
        self.assertEqual(path.read_bytes(), before)

    def test_continue_and_resume_fill_only_a_missing_tail_without_replaying_tools(self):
        path = self.save("interrupted", read_history()[:2])
        before = path.read_bytes()
        code, _, err, requests = self.invoke("--continue", "--interactive", lines="/exit\n")
        self.assertEqual((code, err, requests), (0, "", []))
        self.assertEqual(path.read_bytes(), before)
        with patch("water_agent.agent.loop.execute_tool_call") as execute:
            code, _, _, requests = self.invoke("--resume", "继续", lines="1\n")
            self.assertEqual(code, 0)
            self.assertEqual([m["role"] for m in requests[0]], ["user", "assistant", "tool", "user"])
            result = requests[0][2]
            self.assertEqual(result["tool_call_id"], "read-1")
            self.assertIn("执行结果未知", result["content"])
            self.assertTrue(path.read_bytes().startswith(before))
            code, _, err, requests = self.invoke("--continue", "再问")
            self.assertEqual((code, err), (0, ""))
            self.assertEqual([m for m in requests[0] if m["role"] == "tool"], [result])
            execute.assert_not_called()
        saved = SessionStore.open(path).get_messages()
        self.assertEqual(len(saved), 7)
        self.assertTrue(saved[2]["is_error"])
        self.assertTrue(saved[2]["is_synthetic"])

    def test_unmatched_results_and_broken_middle_are_not_sent_to_model(self):
        history = read_history()
        for i, broken in enumerate([history[2:], [*history[:2], history[-1]], [*history[:3], history[2]]]):
            with self.subTest(i=i):
                path = self.save(f"broken{i}", broken, mtime=100+i)
                before = path.read_bytes()
                code, _, err, requests = self.invoke("--continue", "继续")
                self.assertEqual((code, requests), (1, []))
                self.assertIn("工具", err)
                self.assertIn("条消息", err)
                self.assertIn(path.name, err)
                self.assertEqual(path.read_bytes(), before)

    def test_parallel_results_can_arrive_in_reverse_order(self):
        history = read_history()
        call = history[1]["content"][0]
        history[1]["content"].append({**call, "id": "read-2"})
        history.insert(2, {**history[2], "tool_call_id": "read-2"})
        self.save("parallel", history)
        code, _, err, requests = self.invoke("--continue", "继续")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual([m["tool_call_id"] for m in requests[0] if m["role"] == "tool"],
                         ["read-2", "read-1"])

    def test_invalid_text_block_fails_before_sending_or_appending(self):
        path = self.save("invalid", read_history())
        rows = path.read_bytes().splitlines()
        first = json.loads(rows[1])
        del first["message"]["content"][0]["text"]
        rows[1] = json.dumps(first).encode()
        before = b"\n".join(rows) + b"\n"
        path.write_bytes(before)
        code, _, err, requests = self.invoke("-c", "继续")
        self.assertEqual((code, requests), (1, []))
        self.assertIn("第 2 行", err)
        self.assertEqual(path.read_bytes(), before)

    def test_restored_images_require_image_support_before_sending(self):
        user = text("user", "看图")
        user["content"].append({"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="})
        path = self.save("image", [user, text("assistant", "收到")])
        before = path.read_bytes()
        for args in [("继续",), ("--interactive", "--no-stream")]:
            code, _, err, requests = self.invoke("-c", *args, lines="继续\n/exit\n")
            self.assertEqual((code, requests), (1, []))
            self.assertIn("图片", err)
            self.assertEqual(path.read_bytes(), before)
        code, _, err, requests = self.invoke("-c", "--model-input", "text,image", "继续")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(requests[0][0]["content"][1]["type"], "image_url")

    def test_continue_conflicts_with_no_session(self):
        factory = Mock()
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as raised:
            main(["--no-session", "--continue", "你好"], client_factory=factory)
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--no-session", err.getvalue())
        self.assertIn("--continue", err.getvalue())
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
