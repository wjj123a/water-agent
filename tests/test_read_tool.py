import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.loop import run_agent
from tools.read import create_read_tool


async def run_read_call(cwd, path):
    user = {"role": "user", "content": [{"type": "text", "text": "Read the file."}]}
    assistant = {
        "role": "assistant",
        "content": [{"type": "tool_call", "id": "call-read", "name": "read", "arguments": {"path": path}}],
    }
    final = {"role": "assistant", "content": [{"type": "text", "text": "Done."}]}
    replies = iter((assistant, final))
    requests = []

    async def model(messages):
        requests.append(deepcopy(messages))
        return next(replies)

    history = await run_agent([user], model, {"read": create_read_tool(cwd)})
    return history, requests


class ReadToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_reads_relative_utf8_file_and_returns_content_to_model(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            docs = cwd / "docs"
            docs.mkdir()
            (docs / "note.txt").write_text("你好，Water Agent\n", encoding="utf-8")

            history, requests = await run_read_call(cwd, "docs/note.txt")

        self.assertEqual(len(history), 4)
        self.assertEqual(history[2], {
            "role": "tool_result",
            "tool_call_id": "call-read",
            "tool_name": "read",
            "content": [{"type": "text", "text": "你好，Water Agent\n"}],
            "is_error": False,
        })
        self.assertEqual(requests, [history[:1], history[:3]])

    async def test_reads_an_absolute_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cwd = root / "project"
            cwd.mkdir()
            file_path = root / "note.txt"
            file_path.write_text("An absolute path.\n", encoding="utf-8")

            content = await create_read_tool(cwd)(path=str(file_path.resolve()))

        self.assertEqual(content, [{"type": "text", "text": "An absolute path.\n"}])

    async def test_agent_reports_missing_file_to_model(self):
        with TemporaryDirectory() as directory:
            history, requests = await run_read_call(Path(directory), "missing.txt")

        self.assertEqual(len(history), 4)
        result = history[2]
        self.assertEqual(result["role"], "tool_result")
        self.assertEqual(result["tool_call_id"], "call-read")
        self.assertEqual(result["tool_name"], "read")
        self.assertIs(result["is_error"], True)
        self.assertIn("missing.txt", result["content"][0]["text"])
        self.assertEqual(requests, [history[:1], history[:3]])
