import asyncio
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.tools.ls import create_ls_tool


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


class LsLimitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cwd = Path(self.enterContext(TemporaryDirectory()))
        self.ls = create_ls_tool(self.cwd)

    def create_files(self, names):
        for name in names:
            (self.cwd / name).touch()

    async def test_limit_applies_after_sorting_and_exact_count_has_no_notice(self):
        (self.cwd / "z.txt").touch()
        (self.cwd / "Beta").mkdir()
        (self.cwd / "a.txt").touch()

        self.assertEqual(await self.ls(limit=2), [{
            "type": "text", "text": "a.txt\nBeta/\n\n[2 entries limit reached. Use limit=4 for more]",
        }])
        self.assertEqual(await self.ls(limit=3), [{"type": "text", "text": "a.txt\nBeta/\nz.txt"}])

    async def test_default_limit_is_500_and_can_be_raised(self):
        names = [f"{i:03}.txt" for i in range(501)]
        await asyncio.to_thread(self.create_files, names)
        expected = "\n".join(names[:500]) + "\n\n[500 entries limit reached. Use limit=1000 for more]"
        self.assertEqual(await self.ls(), [{"type": "text", "text": expected}])
        self.assertEqual(await self.ls(limit=1000), [{"type": "text", "text": "\n".join(names)}])

    async def test_utf8_byte_budget_counts_newlines_and_directory_slash(self):
        # 256 个 199 字节的名称、255 个换行、一个目录后缀，恰好 50 KiB。
        names = [f"{i:04}" + "中" * 65 for i in range(256)]
        await asyncio.to_thread(self.create_files, names[:-1])
        (self.cwd / names[-1]).mkdir()
        body = "\n".join(names) + "/"
        self.assertEqual(len(body.encode("utf-8")), 50 * 1024)
        self.assertEqual(await self.ls(), [{"type": "text", "text": body}])

        (self.cwd / "z.txt").touch()
        self.assertEqual(await self.ls(), [{"type": "text", "text": body + "\n\n[50 KiB limit reached]"}])

        # 最后一个目录多一个字节，必须连同斜杠一起省略。
        (self.cwd / names[-1]).rename(self.cwd / (names[-1] + "x"))
        expected = "\n".join(names[:-1]) + "\n\n[50 KiB limit reached]"
        self.assertEqual(await self.ls(), [{"type": "text", "text": expected}])

    async def test_invalid_limits_are_rejected_even_for_an_empty_directory(self):
        for value in (0, -1, 1.5, True, "2", None):
            with self.subTest(limit=value), self.assertRaisesRegex(ValueError, "limit"):
                await self.ls(limit=value)
