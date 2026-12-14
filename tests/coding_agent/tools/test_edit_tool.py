import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.tools.edit import create_edit_tool


async def run_edit_call(cwd, arguments):
    user = {"role": "user", "content": [{"type": "text", "text": "修改文件中的指定片段。"}]}
    assistant = {
        "role": "assistant",
        "content": [{"type": "tool_call", "id": "call-edit", "name": "edit", "arguments": arguments}],
    }
    final = {"role": "assistant", "content": [{"type": "text", "text": "编辑已处理。"}]}
    replies = iter((assistant, final))
    requests = []

    async def model(messages):
        requests.append(deepcopy(messages))
        return next(replies)

    history = await run_agent([user], model, {"edit": create_edit_tool(cwd)})
    return history, requests


class EditToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_replaces_unique_text_and_returns_success(self):
        path = "notes/hello.txt"
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            target = cwd / path
            target.parent.mkdir()
            target.write_bytes("状态：草稿\n说明：保留\n".encode("utf-8"))

            history, requests = await run_edit_call(cwd, {
                "path": path,
                "edits": [{"oldText": "状态：草稿", "newText": "状态：完成"}],
            })

            self.assertEqual(target.read_bytes(), "状态：完成\n说明：保留\n".encode("utf-8"))

        self.assertEqual(len(history), 4)
        self.assertEqual(history[2], {
            "role": "tool_result",
            "tool_call_id": "call-edit",
            "tool_name": "edit",
            "content": [{"type": "text", "text": "Successfully replaced 1 block(s) in notes/hello.txt."}],
            "is_error": False,
        })
        self.assertEqual(requests, [history[:1], history[:3]])

    async def test_matches_every_edit_against_the_original_file(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            target = cwd / "note.txt"
            target.write_bytes(b"before = beta\nmiddle = alpha\n")

            result = await create_edit_tool(cwd)(path="note.txt", edits=[
                {"oldText": "middle = alpha", "newText": "middle = before = beta"},
                {"oldText": "before = beta", "newText": "before = gamma"},
            ])

            self.assertEqual(target.read_bytes(), b"before = gamma\nmiddle = before = beta\n")
        self.assertEqual(result, [{"type": "text", "text": "Successfully replaced 2 block(s) in note.txt."}])

    async def test_preserves_unedited_bytes_and_uses_the_matched_line_endings(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            target = cwd / "note.txt"
            target.write_bytes("\ufeff前言\n第一行\r\n第二行\r\n尾行\n".encode("utf-8"))

            await create_edit_tool(cwd)(path="note.txt", edits=[
                {"oldText": "第一行\n第二行", "newText": "新第一行\n新第二行"},
            ])

            self.assertEqual(target.read_bytes(), "\ufeff前言\n新第一行\r\n新第二行\r\n尾行\n".encode("utf-8"))

    async def test_empty_new_text_deletes_a_block_at_an_absolute_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cwd = root / "project"
            cwd.mkdir()
            target = root / "note.txt"
            target.write_bytes(b"before\nremove\nafter\n")

            result = await create_edit_tool(cwd)(path=str(target), edits=[
                {"oldText": "remove\n", "newText": ""},
            ])

            self.assertEqual(target.read_bytes(), b"before\nafter\n")
        self.assertEqual(result, [{"type": "text", "text": f"Successfully replaced 1 block(s) in {target}."}])

    async def test_agent_reports_failed_matches_without_writing(self):
        cases = (
            ("missing", b"one\n", [{"oldText": "two", "newText": "new"}], "Old text not found"),
            (
                "duplicate", b"same\nsame\n", [{"oldText": "same", "newText": "new"}],
                "Old text matches multiple locations",
            ),
            (
                "overlapping occurrences", b"aaa\n", [{"oldText": "aa", "newText": "new"}],
                "Old text matches multiple locations",
            ),
            (
                "overlapping edits", b"abcd\n",
                [{"oldText": "abc", "newText": "one"}, {"oldText": "bcd", "newText": "two"}],
                "Edits overlap",
            ),
        )
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            target = cwd / "note.txt"
            for case, original, edits, error in cases:
                with self.subTest(case=case):
                    target.write_bytes(original)
                    history, requests = await run_edit_call(cwd, {"path": "note.txt", "edits": edits})

                    self.assertEqual(target.read_bytes(), original)
                    self.assertEqual(len(history), 4)
                    result = history[2]
                    self.assertEqual(result["role"], "tool_result")
                    self.assertEqual(result["tool_call_id"], "call-edit")
                    self.assertEqual(result["tool_name"], "edit")
                    self.assertIs(result["is_error"], True)
                    self.assertIn(error, result["content"][0]["text"])
                    self.assertEqual(requests, [history[:1], history[:3]])

    async def test_does_not_write_earlier_edits_if_a_later_match_is_missing(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            target = cwd / "note.txt"
            original = b"first line\nsecond line\n"
            target.write_bytes(original)

            with self.assertRaisesRegex(ValueError, "Old text not found"):
                await create_edit_tool(cwd)(path="note.txt", edits=[
                    {"oldText": "first line", "newText": "changed line"},
                    {"oldText": "missing", "newText": "new"},
                ])

            self.assertEqual(target.read_bytes(), original)

    async def test_preserves_original_file_if_replacement_fails(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            target = cwd / "note.txt"
            original = b"before\n"
            target.write_bytes(original)

            with patch.object(Path, "replace", side_effect=PermissionError("destination is locked")):
                with self.assertRaisesRegex(PermissionError, "destination is locked"):
                    await create_edit_tool(cwd)(path="note.txt", edits=[
                        {"oldText": "before", "newText": "after"},
                    ])

            self.assertEqual(target.read_bytes(), original)
            self.assertEqual(list(cwd.iterdir()), [target])

    async def test_rejects_empty_edits_and_empty_old_text(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory)
            target = cwd / "note.txt"
            original = b"before\n"
            target.write_bytes(original)
            edit = create_edit_tool(cwd)

            for edits in ([], [{"oldText": "", "newText": "new"}]):
                with self.subTest(edits=edits), self.assertRaises(ValueError):
                    await edit(path="note.txt", edits=edits)

            self.assertEqual(target.read_bytes(), original)
