import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.loop import run_agent
from tools.ls import create_ls_tool


async def run_ls_call(cwd, path):
    user = {"role": "user", "content": [{"type": "text", "text": f"列出 {path}"}]}
    assistant = {
        "role": "assistant",
        "content": [{"type": "tool_call", "id": "call-ls", "name": "ls", "arguments": {"path": path}}],
    }
    final = {"role": "assistant", "content": [{"type": "text", "text": "列好了。"}]}
    replies = iter((assistant, final))
    requests = []

    async def model(messages):
        requests.append(deepcopy(messages))
        return next(replies)

    history = await run_agent([user], model, {"ls": create_ls_tool(cwd)})
    return history, requests


class LsToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_returns_sorted_relative_listing_to_model(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            docs = cwd / "docs"
            pages = docs / "pages"
            pages.mkdir(parents=True)
            (pages / "nested.md").touch()
            (docs / "Beta.md").touch()
            (docs / ".keep").touch()
            (docs / "alpha.md").touch()

            history, requests = await run_ls_call(cwd, "docs")

        self.assertEqual(len(history), 4)
        self.assertEqual(history[2], {
            "role": "tool_result",
            "tool_call_id": "call-ls",
            "tool_name": "ls",
            "content": [{"type": "text", "text": ".keep\nalpha.md\nBeta.md\npages/"}],
            "is_error": False,
        })
        self.assertEqual(requests, [history[:1], history[:3]])

    async def test_lists_workspace_when_path_is_omitted(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            (cwd / "note.txt").touch()

            content = await create_ls_tool(cwd)()

        self.assertEqual(content, [{"type": "text", "text": "note.txt"}])

    async def test_lists_an_absolute_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cwd = root / "project"
            cwd.mkdir()
            other = root / "other"
            other.mkdir()
            (other / "example.txt").touch()

            content = await create_ls_tool(cwd)(path=str(other.resolve()))

        self.assertEqual(content, [{"type": "text", "text": "example.txt"}])

    async def test_reports_an_empty_directory(self):
        with TemporaryDirectory() as directory:
            content = await create_ls_tool(Path(directory))(path=".")

        self.assertEqual(content, [{"type": "text", "text": "(empty directory)"}])

    async def test_agent_reports_invalid_directories_to_model(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            (cwd / "not-a-directory.txt").touch()
            for path in ("missing-dir", "not-a-directory.txt"):
                with self.subTest(path=path):
                    history, requests = await run_ls_call(cwd, path)

                    self.assertEqual(len(history), 4)
                    result = history[2]
                    self.assertEqual(result["role"], "tool_result")
                    self.assertEqual(result["tool_call_id"], "call-ls")
                    self.assertEqual(result["tool_name"], "ls")
                    self.assertIs(result["is_error"], True)
                    self.assertIn(path, result["content"][0]["text"])
                    self.assertEqual(requests, [history[:1], history[:3]])
