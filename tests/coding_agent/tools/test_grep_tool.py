import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.tools.grep import create_grep_tool


async def run_grep_call(cwd, arguments):
    user = {"role": "user", "content": [{"type": "text", "text": "找出相关行。"}]}
    assistant = {
        "role": "assistant",
        "content": [{"type": "tool_call", "id": "call-grep", "name": "grep", "arguments": arguments}],
    }
    final = {"role": "assistant", "content": [{"type": "text", "text": "搜索完成。"}]}
    replies = iter((assistant, final))
    requests = []

    async def model(messages):
        requests.append(deepcopy(messages))
        return next(replies)

    history = await run_agent([user], model, {"grep": create_grep_tool(cwd)})
    return history, requests


class GrepToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_returns_recursive_regex_matches_with_line_numbers(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            docs = cwd / "docs"
            guides = docs / "guides"
            guides.mkdir(parents=True)
            (docs / "notes.md").write_text("TODO3 补充说明 TODO9\ntodo1\n", encoding="utf-8")
            (guides / "setup.md").write_bytes("目标\r\n  TODO12 配置环境  \r\n".encode("utf-8"))
            (cwd / "outside.md").write_text("TODO4\n", encoding="utf-8")

            history, requests = await run_grep_call(cwd, {"pattern": "TODO[0-9]+", "path": "docs"})

        self.assertEqual(len(history), 4)
        self.assertEqual(history[2], {
            "role": "tool_result",
            "tool_call_id": "call-grep",
            "tool_name": "grep",
            "content": [{
                "type": "text",
                "text": "guides/setup.md:2:   TODO12 配置环境  \nnotes.md:1: TODO3 补充说明 TODO9",
            }],
            "is_error": False,
        })
        self.assertEqual(requests, [history[:1], history[:3]])

    async def test_searches_workspace_when_path_is_omitted(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            (cwd / "note.txt").write_text("one\nTODO42\n", encoding="utf-8")
            content = await create_grep_tool(cwd)(r"^TODO\d+$")

        self.assertEqual(content, [{"type": "text", "text": "note.txt:2: TODO42"}])

    async def test_searches_only_the_selected_absolute_file(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cwd = root / "project"
            cwd.mkdir()
            target = root / "target.md"
            target.write_text("TODO1\nnone\nTODO2\n", encoding="utf-8")
            (root / "sibling.md").write_text("TODO3\n", encoding="utf-8")

            content = await create_grep_tool(cwd)("TODO", path=str(target.resolve()))

        self.assertEqual(content, [{"type": "text", "text": "target.md:1: TODO1\ntarget.md:3: TODO2"}])

    async def test_skips_non_utf8_files_when_searching_a_directory(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            (cwd / "binary.dat").write_bytes(b"TODO1\n\xff\n")
            (cwd / "text.md").write_text("TODO2\n", encoding="utf-8")
            content = await create_grep_tool(cwd)("TODO")

        self.assertEqual(content, [{"type": "text", "text": "text.md:1: TODO2"}])

    async def test_reports_no_matches_as_text(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            (cwd / "TODO.md").write_text("no matching content\n", encoding="utf-8")
            content = await create_grep_tool(cwd)("TODO")

        self.assertEqual(content, [{"type": "text", "text": "No matches found"}])

    async def test_agent_returns_search_errors_to_model(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            (cwd / "binary.dat").write_bytes(b"\xff\n")
            cases = (
                ({"pattern": "TODO", "path": "missing-dir"}, "missing-dir"),
                ({"pattern": "["}, "unterminated character set"),
                ({"pattern": "TODO", "path": "binary.dat"}, "utf-8"),
            )
            for arguments, error_text in cases:
                with self.subTest(arguments=arguments):
                    history, requests = await run_grep_call(cwd, arguments)

                    self.assertEqual(len(history), 4)
                    result = history[2]
                    self.assertEqual(result["role"], "tool_result")
                    self.assertEqual(result["tool_call_id"], "call-grep")
                    self.assertEqual(result["tool_name"], "grep")
                    self.assertIs(result["is_error"], True)
                    self.assertIn(error_text, result["content"][0]["text"])
                    self.assertEqual(requests, [history[:1], history[:3]])
