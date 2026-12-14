import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.tools.find import create_find_tool


async def run_find_call(cwd, arguments):
    user = {"role": "user", "content": [{"type": "text", "text": "查找 Markdown 文件。"}]}
    assistant = {
        "role": "assistant",
        "content": [{"type": "tool_call", "id": "call-find", "name": "find", "arguments": arguments}],
    }
    final = {"role": "assistant", "content": [{"type": "text", "text": "查找完成。"}]}
    replies = iter((assistant, final))
    requests = []

    async def model(messages):
        requests.append(deepcopy(messages))
        return next(replies)

    history = await run_agent([user], model, {"find": create_find_tool(cwd)})
    return history, requests


class FindToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_returns_sorted_relative_files_to_model(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            docs = cwd / "docs"
            guides = docs / "guides"
            guides.mkdir(parents=True)
            (docs / "readme.md").touch()
            (guides / "setup.md").touch()
            (guides / "diagram.png").touch()
            (docs / "directory.md").mkdir()
            (cwd / "outside.md").touch()

            history, requests = await run_find_call(cwd, {"pattern": "*.md", "path": "docs"})

        self.assertEqual(len(history), 4)
        self.assertEqual(history[2], {
            "role": "tool_result",
            "tool_call_id": "call-find",
            "tool_name": "find",
            "content": [{"type": "text", "text": "guides/setup.md\nreadme.md"}],
            "is_error": False,
        })
        self.assertEqual(requests, [history[:1], history[:3]])

    async def test_matches_path_patterns_from_the_workspace_root(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            for relative_path in ("guides/intro.md", "guides/extra/setup.md", "pkg/guides/other.md"):
                file_path = cwd / relative_path
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.touch()

            find = create_find_tool(cwd)
            direct = await find("guides/*.md")
            recursive = await find("guides/**/*.md")

        self.assertEqual(direct, [{"type": "text", "text": "guides/intro.md"}])
        self.assertEqual(recursive, [{"type": "text", "text": "guides/extra/setup.md\nguides/intro.md"}])

    async def test_uses_pattern_case_to_choose_case_sensitivity(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            (cwd / "Guide.MD").touch()
            (cwd / "readme.md").touch()
            find = create_find_tool(cwd)

            lowercase = await find("*.md")
            uppercase = await find("*.MD")

        self.assertEqual(lowercase, [{"type": "text", "text": "Guide.MD\nreadme.md"}])
        self.assertEqual(uppercase, [{"type": "text", "text": "Guide.MD"}])

    async def test_searches_an_absolute_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cwd = root / "project"
            cwd.mkdir()
            other = root / "other"
            other.mkdir()
            (other / "example.txt").touch()

            content = await create_find_tool(cwd)("*.txt", path=str(other.resolve()))

        self.assertEqual(content, [{"type": "text", "text": "example.txt"}])

    async def test_reports_no_matches_as_text(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            (cwd / "note.txt").touch()
            content = await create_find_tool(cwd)("*.md")

        self.assertEqual(content, [{"type": "text", "text": "No files found matching pattern"}])

    async def test_agent_reports_invalid_search_directories(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            (cwd / "note.txt").touch()
            for path in ("missing-dir", "note.txt"):
                with self.subTest(path=path):
                    history, requests = await run_find_call(cwd, {"pattern": "*.md", "path": path})

                    self.assertEqual(len(history), 4)
                    result = history[2]
                    self.assertEqual(result["role"], "tool_result")
                    self.assertEqual(result["tool_call_id"], "call-find")
                    self.assertEqual(result["tool_name"], "find")
                    self.assertIs(result["is_error"], True)
                    self.assertIn(path, result["content"][0]["text"])
                    self.assertEqual(requests, [history[:1], history[:3]])

    async def test_rejects_invalid_relative_patterns(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            find = create_find_tool(cwd)
            for pattern in ("", "../*.md", (cwd / "*.md").as_posix()):
                with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                    await find(pattern)
