import unittest
from copy import deepcopy

from water_agent.coding_agent.compaction import (
    CompactionPreparation,
    CutPoint,
    estimate_context_tokens,
    prepare_compaction,
)


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


class PrepareCompactionTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            text("user", "你好"),
            {**text("assistant", "你好"), "stop_reason": "stop"},
            text("user", "读文件"),
            {"role": "assistant", "stop_reason": "tool_use", "content": [
                {"type": "tool_call", "name": "read", "id": "r", "arguments": {"path": "a"}},
            ]},
            {**text("tool_result", "abcdefgh"), "tool_call_id": "r", "tool_name": "read", "is_error": False},
        ]

    def test_split_turn_preserves_complete_tool_group_and_isolates_inputs(self):
        before = deepcopy(self.messages)
        plan = prepare_compaction(self.messages, keep_recent_tokens=2)
        self.assertIsInstance(plan, CompactionPreparation)
        self.assertEqual(plan.cut_point, CutPoint(3, 2))
        self.assertEqual(plan.system_messages, [])
        self.assertEqual(plan.messages_to_summarize, before[:2])
        self.assertEqual(plan.turn_prefix_messages, before[2:3])
        self.assertEqual(plan.kept_messages, before[3:])
        self.assertIsNone(plan.previous_summary)
        self.assertEqual(plan.tokens_before, 13)
        plan.kept_messages[0]["content"][0]["arguments"]["path"] = "changed"
        plan.messages_to_summarize[0]["content"].clear()
        self.assertEqual(self.messages, before)

    def test_whole_turn_keeps_system_separate_and_uses_recent_usage(self):
        messages = [text("system", "规则"), *self.messages, text("user", "继续")]
        messages[4]["usage"] = {"total_tokens": 80}
        plan = prepare_compaction(messages, keep_recent_tokens=2)
        self.assertEqual(plan.cut_point, CutPoint(6, None))
        self.assertEqual(plan.system_messages, messages[:1])
        self.assertEqual(plan.messages_to_summarize, messages[1:6])
        self.assertEqual(plan.turn_prefix_messages, [])
        self.assertEqual(plan.kept_messages, messages[6:])
        self.assertEqual(plan.tokens_before, 84)

    def test_first_turn_can_have_only_a_prefix_to_summarize(self):
        plan = prepare_compaction(self.messages[2:], keep_recent_tokens=2)
        self.assertEqual(plan.cut_point, CutPoint(1, 0))
        self.assertEqual(plan.messages_to_summarize, [])
        self.assertEqual(plan.turn_prefix_messages, self.messages[2:3])

    def test_repeated_compaction_keeps_summary_separate_and_ignores_stale_usage(self):
        messages = [*self.messages[3:], text("assistant", "完成"), text("user", "继续")]
        messages[0]["usage"] = {"total_tokens": 9000}
        plan = prepare_compaction(messages, keep_recent_tokens=2, previous_summary="旧摘要")
        self.assertEqual(plan.previous_summary, "旧摘要")
        self.assertEqual(plan.messages_to_summarize, messages[:3])
        self.assertEqual(plan.kept_messages, messages[3:])
        self.assertEqual(plan.tokens_before, 3 + 4 + 2 + 2 + 2)
        self.assertEqual(plan.messages_to_summarize[0]["usage"], {"total_tokens": 9000})

    def test_tools_affect_estimate_only(self):
        tools = [{"name": "read", "parameters": {"type": "object"}}]
        expected = estimate_context_tokens(self.messages, tool_definitions=tools).tokens
        for summary in (None, "旧摘要"):
            with self.subTest(summary=summary):
                plan = prepare_compaction(self.messages, keep_recent_tokens=2,
                                          previous_summary=summary, tool_definitions=tools)
                self.assertEqual(plan.tokens_before, expected + (3 if summary else 0))
                self.assertEqual(plan.cut_point, CutPoint(3, 2))

    def test_nothing_to_summarize(self):
        for messages in ([], [text("system", "规则")], self.messages[:1], self.messages):
            with self.subTest(messages=messages):
                self.assertIsNone(prepare_compaction(messages, keep_recent_tokens=100))

    def test_rejects_incomplete_or_unmatched_tool_groups(self):
        for messages in (self.messages[:-1], self.messages[:3] + self.messages[4:]):
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                prepare_compaction(messages, keep_recent_tokens=2)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            prepare_compaction(self.messages, keep_recent_tokens=0)
        for invalid in ("  ", 12):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                prepare_compaction(self.messages, keep_recent_tokens=2, previous_summary=invalid)
