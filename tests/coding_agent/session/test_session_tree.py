import asyncio
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def conversation():
    return [
        text("user", "怎么保存？"), text("assistant", "用 JSONL。"),
        text("user", "继续讲"), text("assistant", "每行一条。"),
    ]


class SessionTreeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "demo.jsonl"
        self.store = SessionStore.create(self.path, cwd=self.root)

    def append(self, messages):
        return [self.store.append_message(m) for m in messages]

    def test_empty_then_linear_history_needs_no_migration(self):
        self.assertIsNone(self.store.leaf_id)
        self.assertEqual(self.store.get_tree(), [])
        self.assertEqual(self.store.get_branch(), [])
        ids = self.append(conversation())
        before = self.path.read_bytes()
        restored = SessionStore.open(self.path)
        self.assertEqual(restored.leaf_id, ids[-1])
        self.assertEqual([e["id"] for e in restored.get_branch()], ids)
        self.assertEqual(restored.get_messages(), conversation())
        self.assertEqual(self.path.read_bytes(), before)

    def test_branch_creates_siblings_without_rewriting_original_messages(self):
        ids = self.append(conversation())
        before = self.path.read_bytes()
        self.assertIsNone(self.store.branch(ids[1]))
        switched = self.path.read_bytes()
        self.assertTrue(switched.startswith(before))
        marker = json.loads(switched[len(before):])
        self.assertEqual((marker["type"], marker["target_id"]), ("branch", ids[1]))
        self.assertEqual(self.store.leaf_id, ids[1])
        self.store.branch(ids[1])
        self.assertEqual(self.path.read_bytes(), switched)

        other = text("user", "换个方案")
        new_id = self.store.append_message(other)
        self.assertEqual(self.store.get_branch()[-1]["parent_id"], ids[1])
        self.assertEqual([e["id"] for e in self.store.get_branch(ids[-1])], ids)
        self.assertEqual(self.store.leaf_id, new_id)
        self.assertEqual(self.store.get_messages(), [*conversation()[:2], other])
        root, = self.store.get_tree()
        parent, = root["children"]
        old, new = parent["children"]
        self.assertEqual([n["entry"]["id"] for n in [root, parent, old, new]], [*ids[:3], new_id])
        self.assertEqual(old["children"][0]["entry"]["id"], ids[3])
        self.assertEqual(new["children"], [])
        self.assertEqual(self.path.read_bytes().count(b"\n"), 7)

    def test_switch_without_appending_survives_both_recovery_paths(self):
        ids = self.append(conversation())
        self.store.branch(ids[1])
        other = [text("user", "换个方案"), text("assistant", "用 SQLite。")]
        _, alt_id = self.append(other)
        self.store.branch(ids[3])

        recent = SessionStore.open_recent(self.root, cwd=self.root)
        self.assertEqual(recent.leaf_id, ids[3])
        self.assertEqual(recent.get_messages(), conversation())
        recent.branch(alt_id)
        info, = SessionStore.list_sessions(self.root, cwd=self.root)
        selected = SessionStore.open_selected(info, cwd=self.root)
        self.assertEqual(selected.get_messages(), [*conversation()[:2], *other])
        self.assertEqual([e["id"] for e in selected.get_branch(ids[-1])], ids)

    def test_resumed_prompt_sees_and_extends_only_selected_path(self):
        ids = self.append(conversation())
        self.store.branch(ids[1])
        alt_ids = self.append([text("user", "换个方案"), text("assistant", "用 SQLite。")])
        self.store.branch(ids[-1])
        answer = text("assistant", "是的。")
        requests = []

        async def model(history):
            requests.append(deepcopy(history))
            return answer

        session = AgentSession(model, {}, system_prompt="简答", initial_store=SessionStore.open(self.path))
        result = asyncio.run(session.prompt("逐行读取吗？"))
        question = text("user", "逐行读取吗？")
        self.assertEqual(requests, [[text("system", "简答"), *conversation(), question]])
        restored = SessionStore.open(self.path)
        self.assertEqual(restored.get_messages(), result[1:])
        self.assertEqual(restored.get_branch()[-2]["parent_id"], ids[-1])
        self.assertEqual([e["id"] for e in restored.get_branch(alt_ids[-1])], [*ids[:2], *alt_ids])

    def test_tree_and_path_are_independent_copies(self):
        ids = self.append(conversation())
        tree = self.store.get_tree()
        tree[0]["children"].clear()
        tree[0]["entry"]["message"]["content"][0]["text"] = "覆盖"
        path = self.store.get_branch()
        path[1]["parent_id"] = None
        path[-1]["message"]["content"].clear()
        self.assertEqual(self.store.get_messages(), conversation())
        self.assertEqual(self.store.get_branch()[1]["parent_id"], ids[0])
        self.assertEqual(len(self.store.get_tree()[0]["children"]), 1)

    def test_unknown_id_or_stale_writer_does_not_change_position(self):
        ids = self.append(conversation())
        before = self.path.read_bytes()
        for fn in (self.store.get_branch, self.store.branch):
            with self.assertRaises(ValueError):
                fn("missing")
        self.assertEqual(self.path.read_bytes(), before)
        SessionStore.open(self.path).append_message(text("user", "其他写入"))
        after = self.path.read_bytes()
        with self.assertRaises(RuntimeError):
            self.store.branch(ids[1])
        self.assertEqual(self.store.leaf_id, ids[-1])
        self.assertEqual(self.path.read_bytes(), after)

    def test_branch_never_splits_parallel_tool_results(self):
        calls = {"role": "assistant", "content": [
            {"type": "tool_call", "id": name, "name": "read", "arguments": {"path": name}}
            for name in ("a", "b")
        ]}
        results = [
            {**text("tool_result", name), "tool_name": "read", "tool_call_id": name, "is_error": False}
            for name in ("b", "a")
        ]
        messages = [text("user", "读两个文件"), calls, *results, text("assistant", "已读")]
        ids = self.append(messages)
        before = self.path.read_bytes()
        for target in ids[1:3]:
            with self.assertRaisesRegex(ValueError, "工具"):
                self.store.branch(target)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.store.leaf_id, ids[-1])
        self.store.branch(ids[3])
        self.assertEqual(self.store.get_messages(), messages[:4])
        self.assertEqual(SessionStore.open_recent(self.root, cwd=self.root).get_messages(), messages[:4])

    def test_sibling_tool_calls_with_the_same_id_stay_on_their_own_paths(self):
        ids = self.append(conversation()[:2])
        call = {"role": "assistant", "content": [
            {"type": "tool_call", "id": "read-1", "name": "read", "arguments": {"path": "note.txt"}}
        ]}

        def add_turn(value):
            return self.append([
                text("user", "读文件"), call,
                {**text("tool_result", value), "tool_name": "read", "tool_call_id": "read-1", "is_error": False},
                text("assistant", value),
            ])

        left = add_turn("蓝色")
        self.store.branch(ids[-1])
        right = add_turn("绿色")
        self.store.branch(left[-1])
        store = SessionStore.open_recent(self.root, cwd=self.root)
        self.assertEqual(store.get_messages()[-2]["content"][0]["text"], "蓝色")
        self.assertEqual(store.get_branch(right[-1])[-2]["message"]["content"][0]["text"], "绿色")

        # 模拟文件中最后一条操作被改成切换到尚未收到工具结果的节点。
        rows = self.path.read_bytes().splitlines()
        marker = json.loads(rows[-1])
        rows[-1] = json.dumps({**marker, "target_id": left[1]}).encode()
        self.path.write_bytes(b"\n".join(rows) + b"\n")
        with self.assertRaisesRegex(ValueError, "工具"):
            SessionStore.open(self.path)

    def test_invalid_branch_target_or_parent_fails_at_its_line(self):
        ids = self.append(conversation())
        self.store.branch(ids[1])
        self.store.append_message(text("user", "换个方案"))
        rows = [json.loads(line) for line in self.path.read_bytes().splitlines()]
        marker = rows[5]
        for index, change in [
            (5, {"target_id": "missing"}), (5, {"target_id": rows[0]["id"]}),
            (5, {"target_id": marker["id"]}), (5, {"target_id": rows[6]["id"]}),
            (5, {"target_id": None}), (5, {"id": ids[0]}),
            (6, {"parent_id": ids[-1]}), (6, {"parent_id": marker["id"]}),
        ]:
            with self.subTest(change=change):
                bad = rows.copy()
                bad[index] = {**bad[index], **change}
                data = b"".join(json.dumps(row).encode() + b"\n" for row in bad)
                self.path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, f"第 {index + 1} 行"):
                    SessionStore.open(self.path)
                self.assertEqual(self.path.read_bytes(), data)

    def test_deep_tree_does_not_require_python_recursion(self):
        # 直接构造有效线性文件，避免逐条打开一千多个文件句柄。
        with self.path.open("ab") as file:
            for i in range(1200):
                row = {"type": "message", "id": str(i), "parent_id": str(i - 1) if i else None,
                       "timestamp": "2026-12-13T00:00:00Z", "message": text("user", str(i))}
                file.write(json.dumps(row).encode() + b"\n")
        store = SessionStore.open(self.path)
        self.assertEqual(len(store.get_branch()), 1200)
        root, = store.get_tree()
        for _ in range(1199):
            root, = root["children"]
        self.assertEqual(root["entry"]["id"], "1199")


if __name__ == "__main__":
    unittest.main()
