import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.tools.write import create_write_tool


async def run_write_call(cwd, arguments):
    user = {"role": "user", "content": [{"type": "text", "text": "写入文本文件。"}]}
    assistant = {
        "role": "assistant",
        "content": [{"type": "tool_call", "id": "call-write", "name": "write", "arguments": arguments}],
    }
    final = {"role": "assistant", "content": [{"type": "text", "text": "写入已处理。"}]}
    replies = iter((assistant, final))
    requests = []

    async def model(messages):
        requests.append(deepcopy(messages))
        return next(replies)

    history = await run_agent([user], model, {"write": create_write_tool(cwd)})
    return history, requests


class WriteToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_creates_nested_utf8_file_and_returns_success(self):
        path = "notes/hello.txt"
        file_text = "你好\n"
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            history, requests = await run_write_call(cwd, {"path": path, "content": file_text})
            self.assertEqual((cwd / path).read_bytes(), file_text.encode("utf-8"))

        self.assertEqual(len(history), 4)
        self.assertEqual(history[2], {
            "role": "tool_result",
            "tool_call_id": "call-write",
            "tool_name": "write",
            "content": [{"type": "text", "text": "Successfully wrote to notes/hello.txt"}],
            "is_error": False,
        })
        self.assertEqual(requests, [history[:1], history[:3]])

    async def test_overwrites_the_file_and_preserves_line_endings(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            target = cwd / "note.txt"
            target.write_bytes(b"previous content that must be overwritten")
            file_text = "新内容\r\n下一行\n末尾"

            result = await create_write_tool(cwd)(path="note.txt", content=file_text)

            self.assertEqual(target.read_bytes(), file_text.encode("utf-8"))
        self.assertEqual(result, [{"type": "text", "text": "Successfully wrote to note.txt"}])

    async def test_accepts_empty_content(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            target = cwd / "note.txt"
            target.write_bytes(b"previous content")

            result = await create_write_tool(cwd)(path="note.txt", content="")

            self.assertEqual(target.read_bytes(), b"")
        self.assertEqual(result, [{"type": "text", "text": "Successfully wrote to note.txt"}])

    async def test_writes_to_an_absolute_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cwd = root / "project"
            cwd.mkdir()
            target = root / "other" / "note.txt"
            path = str(target)

            result = await create_write_tool(cwd)(path=path, content="outside the project directory")

            self.assertEqual(target.read_bytes(), b"outside the project directory")
        self.assertEqual(result, [{"type": "text", "text": f"Successfully wrote to {path}"}])

    async def test_agent_reports_write_path_conflicts(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            blocked_directory = cwd / "existing-dir"
            blocked_directory.mkdir()
            (blocked_directory / "keep.txt").write_bytes(b"keep this file")
            blocker = cwd / "blocked.txt"
            blocker.write_bytes(b"keep this parent path")

            for path, conflict in (("existing-dir", "existing-dir"), ("blocked.txt/child.txt", "blocked.txt")):
                with self.subTest(path=path):
                    history, requests = await run_write_call(cwd, {"path": path, "content": "new content"})

                    self.assertEqual(len(history), 4)
                    result = history[2]
                    self.assertEqual(result["role"], "tool_result")
                    self.assertEqual(result["tool_call_id"], "call-write")
                    self.assertEqual(result["tool_name"], "write")
                    self.assertIs(result["is_error"], True)
                    self.assertIn(conflict, result["content"][0]["text"])
                    self.assertEqual(requests, [history[:1], history[:3]])

            self.assertEqual((blocked_directory / "keep.txt").read_bytes(), b"keep this file")
            self.assertEqual(blocker.read_bytes(), b"keep this parent path")

    async def test_missing_content_is_an_error_and_keeps_the_file(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            target = cwd / "note.txt"
            target.write_bytes(b"keep this content")

            history, requests = await run_write_call(cwd, {"path": "note.txt"})

            self.assertEqual(target.read_bytes(), b"keep this content")
        self.assertEqual(len(history), 4)
        result = history[2]
        self.assertEqual(result["tool_call_id"], "call-write")
        self.assertIs(result["is_error"], True)
        self.assertIn("content", result["content"][0]["text"])
        self.assertEqual(requests, [history[:1], history[:3]])
