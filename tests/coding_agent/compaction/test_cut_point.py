import unittest
from copy import deepcopy

from water_agent.coding_agent.compaction import CutPoint, find_cut_point


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def read_call(call_id):
    return {"type": "tool_call", "id": call_id, "name": "read", "arguments": {"path": "a"}}


def result(call_id, value):
    return {**text("tool_result", value), "tool_call_id": call_id, "tool_name": "read", "is_error": False}


class CutPointTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            text("user", "你好"),
            {**text("assistant", "你好"), "stop_reason": "stop"},
            text("user", "读文件"),
            {"role": "assistant", "content": [read_call("r")], "stop_reason": "tool_use"},
            result("r", "abcdefgh"),
        ]

    def test_exact_target_at_user_keeps_whole_turn_and_ignores_request_usage(self):
        messages = self.history[:3] + [{**text("assistant", "完成"), "usage": {"total_tokens": 900}}]
        cut = find_cut_point(messages, keep_recent_tokens=5)
        self.assertEqual(cut, CutPoint(first_kept_index=2, turn_start_index=None))
        self.assertFalse(cut.is_split_turn)

    def test_trailing_tool_result_keeps_call_and_marks_turn_prefix(self):
        before = deepcopy(self.history)
        cut = find_cut_point(self.history, keep_recent_tokens=2)
        self.assertEqual(cut, CutPoint(first_kept_index=3, turn_start_index=2))
        self.assertTrue(cut.is_split_turn)
        self.assertEqual(self.history, before)

    def test_result_in_middle_moves_cut_after_entire_group(self):
        messages = self.history + [text("assistant", "好")]
        self.assertEqual(find_cut_point(messages, keep_recent_tokens=2), CutPoint(5, 2))
        messages.append(text("user", "继续"))
        self.assertEqual(find_cut_point(messages, keep_recent_tokens=4), CutPoint(5, 2))

    def test_multiple_tool_results_stay_with_the_same_call_message(self):
        self.history[3]["content"].append(read_call("s"))
        self.history.append(result("s", "x" * 8000))
        self.assertEqual(find_cut_point(self.history, keep_recent_tokens=10), CutPoint(3, 2))
        self.history.append(text("user", "继续"))
        self.assertEqual(find_cut_point(self.history, keep_recent_tokens=2003), CutPoint(6, None))

    def test_system_stays_separate_and_indices_refer_to_original_list(self):
        system = text("system", "x" * 8000)
        self.assertEqual(find_cut_point([system, *self.history], keep_recent_tokens=2), CutPoint(4, 3))
        self.assertIsNone(find_cut_point([system, *self.history[:2]], keep_recent_tokens=4))

    def test_no_compressible_prefix(self):
        for messages in ([], [text("system", "提示")], self.history[:1], self.history):
            with self.subTest(messages=messages):
                self.assertIsNone(find_cut_point(messages, keep_recent_tokens=100))
        self.assertIsNone(find_cut_point(self.history[:1], keep_recent_tokens=1))

    def test_zero_is_a_valid_turn_start(self):
        cut = find_cut_point(self.history[:2], keep_recent_tokens=1)
        self.assertEqual(cut, CutPoint(1, 0))
        self.assertTrue(cut.is_split_turn)

    def test_invalid_target(self):
        for target in (0, -1, True, 1.5, "4"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                find_cut_point(self.history, keep_recent_tokens=target)
