import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from water_agent.ai.providers.openai_chat import build_assistant_message
from water_agent.coding_agent.compaction import (
    ContextUsageEstimate,
    calculate_context_tokens,
    estimate_context_tokens,
    estimate_tokens,
    should_compact,
)
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def reply(value, total, output=0, reason="stop"):
    usage = SimpleNamespace(prompt_tokens=total - output, completion_tokens=output, total_tokens=total)
    return build_assistant_message([{"type": "text", "text": value}], reason, usage)


class ContextEstimateTests(unittest.TestCase):
    def test_prefer_total_or_fall_back_to_components(self):
        usage = {"input_tokens": 70, "output_tokens": 10}
        self.assertEqual(calculate_context_tokens({**usage, "total_tokens": 83}), 83)
        self.assertEqual(calculate_context_tokens({**usage, "total_tokens": 0}), 80)
        self.assertEqual(calculate_context_tokens(usage), 80)
        for value in [None, {}, {"total_tokens": 0}, {"total_tokens": True},
                      {"total_tokens": -1}, {"input_tokens": "70", "output_tokens": 10}]:
            with self.subTest(value=value):
                self.assertEqual(calculate_context_tokens(value), 0)

    def test_only_latest_usage_and_following_messages_contribute(self):
        messages = [
            text("user", "你好"), reply("你好呀", 60, 5),
            text("user", "怎么保存？"), reply("用 JSONL。", 80, 10),
            text("user", "continue"),
        ]
        before = deepcopy(messages)
        result = estimate_context_tokens(messages)
        self.assertEqual(result, ContextUsageEstimate(
            tokens=82, usage_tokens=80, trailing_tokens=2, last_usage_index=3,
        ))
        self.assertEqual(messages, before)
        self.assertTrue(should_compact(result.tokens, 100, reserve_tokens=20))

    def test_error_aborted_and_zero_usage_cannot_replace_last_valid_usage(self):
        messages = [
            reply("ok", 80), reply("err", 900, reason="error"),
            reply("stop", 999, reason="aborted"), reply("test", 0),
            {**text("user", "hi"), "usage": {"total_tokens": 1000}},
        ]
        self.assertEqual(estimate_context_tokens(messages), ContextUsageEstimate(84, 80, 4, 0))

    def test_no_usage_estimates_system_user_and_assistant(self):
        self.assertEqual(estimate_context_tokens([]), ContextUsageEstimate(0, 0, 0, None))
        messages = [text("system", "abcd"), text("user", "你好"), text("assistant", "ABCDE")]
        self.assertEqual(estimate_context_tokens(messages), ContextUsageEstimate(5, 0, 5, None))

    def test_blocks_round_once_and_images_ignore_base64_length(self):
        message = {"role": "user", "content": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "bcd"},
            {"type": "image", "mime_type": "image/png", "data": "A" * 100000},
        ]}
        self.assertEqual(estimate_tokens(message), 1201)
        self.assertEqual(estimate_tokens(text("user", "中文abc")), 3)
        self.assertEqual(estimate_tokens(text("user", "")), 0)

    def test_tool_name_arguments_and_result_then_usage_based_tail(self):
        call = {"role": "assistant", "stop_reason": "tool_use", "content": [{
            "type": "tool_call", "id": "read-1", "name": "read", "arguments": {"path": "a.txt"},
        }]}
        result = {**text("tool_result", "abcdefgh"), "tool_name": "read",
                  "tool_call_id": "read-1", "is_error": False}
        # read 加上 {"path":"a.txt"} 共 20 个 ASCII 字符。
        self.assertEqual(estimate_tokens(call), 5)
        self.assertEqual(estimate_context_tokens([call, result]), ContextUsageEstimate(7, 0, 7, None))
        call["usage"] = {"total_tokens": 80}
        self.assertEqual(estimate_context_tokens([call, result]), ContextUsageEstimate(82, 80, 2, 0))

    def test_inactive_branch_usage_is_excluded_after_reopen(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.jsonl"
            store = SessionStore.create(path, cwd=tmp)
            store.append_message(text("user", "你好"))
            shared = store.append_message(reply("你好呀", 60))
            store.append_message(text("user", "旧分支"))
            store.append_message(reply("旧回复", 900))
            store.branch(shared)
            store.append_message(text("user", "continue"))
            messages = SessionStore.open(path).get_messages()
        self.assertEqual(estimate_context_tokens(messages), ContextUsageEstimate(62, 60, 2, 1))


class CompactionThresholdTests(unittest.TestCase):
    def test_threshold_is_strict_and_can_be_disabled(self):
        for tokens, expected in [(79, False), (80, False), (81, True), (110, True)]:
            with self.subTest(tokens=tokens):
                self.assertIs(should_compact(tokens, 100, reserve_tokens=20), expected)
        self.assertFalse(should_compact(110, 100, reserve_tokens=20, enabled=False))
        self.assertFalse(should_compact(100, 100, reserve_tokens=0))

    def test_invalid_budgets_are_rejected(self):
        for used, window, reserve in [(-1, 100, 20), (1, 0, 0), (1, 100, -1),
                                      (1, 100, 100), (1, 100, 101), (True, 100, 1)]:
            with self.subTest(values=(used, window, reserve)), self.assertRaises(ValueError):
                should_compact(used, window, reserve_tokens=reserve)


if __name__ == "__main__":
    unittest.main()
