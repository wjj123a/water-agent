import json
import subprocess
import sys
import unittest
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.coding_agent.session.store import SessionStore


def conversation():
    return [
        {"role": "user", "content": [{"type": "text", "text": "读 note.txt"}]},
        {
            "role": "assistant",
            "content": [{"type": "tool_call", "id": "read-1", "name": "read",
                         "arguments": {"path": "note.txt"}}],
            "stop_reason": "tool_use",
        },
        {
            "role": "tool_result", "tool_call_id": "read-1", "tool_name": "read",
            "content": [{"type": "text", "text": "蓝色"}], "is_error": False,
        },
        {
            "role": "assistant", "content": [{"type": "text", "text": "蓝色。"}],
            "stop_reason": "stop",
            "usage": {"input_tokens": 21, "output_tokens": 3, "total_tokens": 24},
        },
    ]


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "sessions" / "demo.jsonl"

    def rows(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def test_create_writes_header_and_never_overwrites(self):
        with self.assertRaises(FileNotFoundError):
            SessionStore.open(self.path)
        store = SessionStore.create(str(self.path), cwd=str(self.root / "src" / ".."))
        self.assertEqual(store.get_messages(), [])
        header, = self.rows()
        self.assertEqual(header["type"], "session")
        self.assertEqual(header["version"], 1)
        self.assertTrue(header["id"])
        self.assertEqual(header["cwd"], str(self.root.resolve()))
        self.assertIsNotNone(datetime.fromisoformat(header["timestamp"]).tzinfo)
        self.assertEqual(SessionStore.open(self.path).get_messages(), [])
        before = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            SessionStore.create(self.path, cwd=self.root)
        self.assertEqual(self.path.read_bytes(), before)

    def test_append_keeps_existing_bytes_and_links_one_row_per_message(self):
        store = SessionStore.create(self.path, cwd=self.root)
        messages = conversation()
        messages[2]["content"][0]["text"] = "蓝色\n第二行"
        ids = []
        for message in messages:
            before = self.path.read_bytes()
            entry_id = store.append_message(message)
            self.assertIsInstance(entry_id, str)
            self.assertTrue(entry_id)
            self.assertNotIn(entry_id, ids)
            ids.append(entry_id)
            after = self.path.read_bytes()
            self.assertTrue(after.startswith(before))
            self.assertTrue(after.endswith(b"\n"))
            self.assertEqual(after[len(before):].count(b"\n"), 1)

        entries = self.rows()[1:]
        self.assertEqual([e["type"] for e in entries], ["message"] * 4)
        self.assertEqual([e["id"] for e in entries], ids)
        self.assertEqual([e["parent_id"] for e in entries], [None, *ids[:-1]])
        self.assertEqual([e["message"] for e in entries], messages)
        for entry in entries:
            self.assertIsNotNone(datetime.fromisoformat(entry["timestamp"]).tzinfo)
        self.assertEqual(store.get_messages(), messages)

    def test_fresh_process_restores_tool_history_then_continues(self):
        store = SessionStore.create(self.path, cwd=self.root)
        messages = conversation()
        for message in messages:
            store.append_message(message)

        child = """
import json, sys
from water_agent.coding_agent.session.store import SessionStore

store = SessionStore.open(sys.argv[1])
print(json.dumps(store.get_messages()))
store.append_message(json.load(sys.stdin))
"""
        question = {"role": "user", "content": [{"type": "text", "text": "刚读到了什么？"}]}
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", child, str(self.path)],
            cwd=Path(__file__).resolve().parents[3], input=json.dumps(question),
            capture_output=True, encoding="utf-8", timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), messages)
        self.assertEqual(SessionStore.open(self.path).get_messages(), [*messages, question])
        rows = self.rows()
        self.assertEqual(rows[-1]["parent_id"], rows[-2]["id"])

    def test_stale_store_cannot_append_after_file_grows_or_disappears(self):
        store = SessionStore.create(self.path, cwd=self.root)
        user, call, *_ = conversation()
        store.append_message(user)
        SessionStore.open(self.path).append_message(call)
        before = self.path.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "重新打开"):
            store.append_message(call)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(store.get_messages(), [user])

        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            store.append_message(call)
        self.assertFalse(self.path.exists())

    def test_mutations_of_input_and_output_do_not_change_history(self):
        store = SessionStore.create(self.path, cwd=self.root)
        message = conversation()[0]
        original = deepcopy(message)
        store.append_message(message)
        message["content"][0]["text"] = "改输入"
        store.get_messages()[0]["content"][0]["text"] = "改输出"
        self.assertEqual(store.get_messages(), [original])
        self.assertEqual(SessionStore.open(self.path).get_messages(), [original])

    def test_rejected_message_does_not_advance_parent_or_change_file(self):
        store = SessionStore.create(self.path, cwd=self.root)
        user, call, *_ = conversation()
        first = store.append_message(user)
        before = self.path.read_bytes()
        for bad in [
            {"role": "system", "content": []},
            {"type": "text_delta", "delta": "蓝"},
            {"role": "assistant", "content": "蓝色"},
            {**call, "extra": object()},
        ]:
            with self.subTest(message=bad), self.assertRaises((TypeError, ValueError)):
                store.append_message(bad)
            self.assertEqual(self.path.read_bytes(), before)
            self.assertEqual(store.get_messages(), [user])
        store.append_message(call)
        self.assertEqual(self.rows()[-1]["parent_id"], first)

    def assert_corrupt(self, data, line):
        self.path.write_bytes(data)
        with self.assertRaises(ValueError) as caught:
            SessionStore.open(self.path)
        self.assertIn(self.path.name, str(caught.exception))
        self.assertRegex(str(caught.exception), rf"(?:第\s*|:){line}(?:\s*行|:|\b)")
        self.assertEqual(self.path.read_bytes(), data)

    def test_invalid_header_and_truncated_or_unreadable_lines(self):
        store = SessionStore.create(self.path, cwd=self.root)
        store.append_message(conversation()[0])
        data = self.path.read_bytes()
        header = self.rows()[0]
        for bad, line in [
            (b"", 1), (b"{}\n", 1),
            (json.dumps({**header, "version": 999}).encode() + b"\n", 1),
            (json.dumps({**header, "version": True}).encode() + b"\n", 1),
            (data.rstrip(b"\r\n"), 2), (data + b'{"type":', 3),
            (data + b"\xff\n", 3), (data + b"{}\n", 3),
        ]:
            with self.subTest(data=bad):
                self.assert_corrupt(bad, line)

    def test_invalid_entry_or_broken_parent_chain_is_reported(self):
        store = SessionStore.create(self.path, cwd=self.root)
        for message in conversation()[:2]:
            store.append_message(message)
        header, first, second = self.rows()
        for change in [
            {"id": first["id"]}, {"parent_id": "missing"}, {"parent_id": None},
            {"type": "unknown"}, {"message": {}},
        ]:
            with self.subTest(change=change):
                rows = [header, first, {**second, **change}]
                self.assert_corrupt(b"".join(json.dumps(r).encode() + b"\n" for r in rows), 3)


if __name__ == "__main__":
    unittest.main()
