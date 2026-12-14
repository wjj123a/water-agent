import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.coding_agent.tools.find import create_find_tool
from water_agent.coding_agent.tools.grep import create_grep_tool


class SearchLimitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cwd = Path(self.enterContext(TemporaryDirectory()))
        self.find = create_find_tool(self.cwd)
        self.grep = create_grep_tool(self.cwd)

    def create_files(self, names):
        for name in reversed(names):
            (self.cwd / name).touch()

    async def test_find_sorts_before_limiting_and_can_raise_default(self):
        names = [f"{i:04}.txt" for i in range(1001)]
        await asyncio.to_thread(self.create_files, names)
        expected = "\n".join(names[:1000]) + "\n\n[1000 results limit reached. Use limit=2000 for more]"
        self.assertEqual(await self.find("*.txt"), [{"type": "text", "text": expected}])
        self.assertEqual(await self.find("*.txt", limit=1001), [{"type": "text", "text": "\n".join(names)}])

    async def test_find_counts_utf8_bytes_in_relative_paths(self):
        names = [f"{i:04}" + "中" * 65 for i in range(257)]
        await asyncio.to_thread(self.create_files, names)
        expected = "\n".join(names[:256]) + "\n\n[50 KiB limit reached]"
        self.assertEqual(await self.find("*"), [{"type": "text", "text": expected}])

    async def test_grep_counts_matching_lines_across_files_and_can_raise_default(self):
        (self.cwd / "b.txt").write_bytes(b"skip\nTODO\n")
        (self.cwd / "a.txt").write_bytes(b"TODO TODO\n" * 100)
        body = "\n".join(f"a.txt:{i}: TODO TODO" for i in range(1, 101))
        expected = body + "\n\n[100 matches limit reached. Use limit=200 for more]"
        self.assertEqual(await self.grep("TODO"), [{"type": "text", "text": expected}])
        self.assertEqual(await self.grep("TODO", limit=101), [{"type": "text", "text": body + "\nb.txt:2: TODO"}])

    async def test_grep_counts_prefix_and_preserves_only_complete_rows(self):
        prefix = "a.txt:1: "
        value = "x" * (51200 - len(prefix))
        (self.cwd / "a.txt").write_bytes((value + "\nx\n").encode())
        expected = prefix + value + "\n\n[50 KiB limit reached]"
        self.assertEqual(await self.grep("x"), [{"type": "text", "text": expected}])
        (self.cwd / "a.txt").write_bytes((value + "x\n").encode())
        self.assertEqual(await self.grep("x"), [{"type": "text", "text": "[50 KiB limit reached]"}])

    async def test_invalid_limits_are_rejected_even_without_matches(self):
        for tool in (self.find, self.grep):
            for value in (0, -1, True, 1.5, "3", None):
                with self.subTest(tool=tool.__name__, value=value), self.assertRaisesRegex(ValueError, "limit"):
                    await tool("missing", limit=value)
