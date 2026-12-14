import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.tools.read import create_read_tool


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


class ReadPageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        workspace = Path(self.enterContext(TemporaryDirectory()))
        self.note = workspace / "note.txt"
        self.read = create_read_tool(workspace)

    async def read_text(self, **options):
        result = await self.read(path="note.txt", **options)
        return result[0]["text"]

    async def test_empty_file_and_exact_limits_have_no_notice(self):
        for text in ("", "甲\n乙\n", "甲\n乙", "x" * 51200):
            with self.subTest(length=len(text)):
                self.note.write_bytes(text.encode("utf-8"))
                self.assertEqual(await self.read_text(limit=2), text)

    async def test_line_cap_applies_even_when_a_larger_limit_is_requested(self):
        prefix = "line\n" * 2000
        self.note.write_bytes((prefix + "last").encode("utf-8"))
        for options in ({}, {"limit": 3000}):
            with self.subTest(options=options):
                self.assertEqual(await self.read_text(**options), prefix + "\n[Use offset=2001 to continue.]")
        self.assertEqual(await self.read_text(offset=2001), "last")

    async def test_utf8_byte_cap_keeps_whole_lines_and_uses_absolute_offsets(self):
        first = "甲" * 17066 + "\n"  # 51199 UTF-8 bytes
        self.note.write_bytes(("skip\n" + first + "乙\n").encode("utf-8"))
        self.assertEqual(await self.read_text(offset=2), first + "\n[Use offset=3 to continue.]")
        self.assertEqual(await self.read_text(offset=3), "乙\n")

    async def test_oversized_starting_line_reports_the_line_and_can_be_skipped(self):
        self.note.write_bytes(("x" * 120000 + "\nnext\n").encode("utf-8"))
        with self.assertRaises(ValueError) as error:
            await self.read_text()
        self.assertIn("line 1", str(error.exception).lower())
        self.assertIn("51200", str(error.exception))
        self.assertEqual(await self.read_text(offset=2), "next\n")

    async def test_invalid_ranges_are_rejected(self):
        self.note.write_bytes(b"one\ntwo\n")
        for field in ("offset", "limit"):
            for value in (0, -1, True, 1.5):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        await self.read_text(**{field: value})
        with self.assertRaisesRegex(ValueError, "offset"):
            await self.read_text(offset=3)
