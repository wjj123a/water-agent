import asyncio
import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

from water_agent.ai.providers.openai_chat import OpenAIChatModel
from water_agent.coding_agent.compaction import (
    ContextBudget,
    ContextBudgetExceeded,
    SummaryError,
    generate_summary,
    prepare_compaction,
)

HISTORY = (
    "## 目标\n检查文件\n## 约束与偏好\n只读\n## 进展\n已问候\n"
    "## 关键决策\n无\n## 下一步\n读取文件\n## 关键上下文\na.txt"
)
PREFIX = "## 本轮请求\n读文件\n## 本轮进展\n尚无\n## 待处理\n读取文件"


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def reply(value, reason="stop"):
    return {**text("assistant", value), "stop_reason": reason}


def payload(call):
    messages, = call.args
    return json.loads(messages[1]["content"][0]["text"])


class GenerateSummaryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.messages = [
            text("system", "PRIVATE_SYSTEM"),
            text("user", "你好"),
            {**reply("你好"), "usage": {"total_tokens": 80}},
            text("user", "读文件"),
            {"role": "assistant", "stop_reason": "tool_use", "content": [
                {"type": "tool_call", "id": "r", "name": "read", "arguments": {"path": "a.txt"}},
            ]},
            {**text("tool_result", "abcdefgh"), "tool_name": "read", "tool_call_id": "r", "is_error": False},
        ]
        self.split = prepare_compaction(self.messages, keep_recent_tokens=2)
        self.whole = prepare_compaction(self.messages[:4], keep_recent_tokens=3)

    async def test_history_uses_only_transcript_and_joins_text_blocks(self):
        response = reply(HISTORY[:12])
        response["content"].append({"type": "text", "text": HISTORY[12:]})
        model = AsyncMock(return_value=response)
        before = deepcopy(self.whole)
        self.assertEqual(await generate_summary(self.whole, model), HISTORY)
        self.assertEqual(self.whole, before)
        model.assert_awaited_once()
        call = model.await_args
        self.assertEqual(call.kwargs, {"allow_tools": False})
        self.assertEqual([m["role"] for m in call.args[0]], ["system", "user"])
        self.assertIn("## 目标", call.args[0][0]["content"][0]["text"])
        self.assertNotIn("PRIVATE_SYSTEM", str(call))
        self.assertNotIn("读文件", str(call))
        data = payload(call)
        self.assertNotIn("usage", str(data))
        self.assertEqual([m["role"] for m in data["messages"]], ["user", "assistant"])

    async def test_split_updates_previous_summary_and_isolates_turn_prefix(self):
        plan = prepare_compaction(self.messages, keep_recent_tokens=2, previous_summary="旧目标")
        model = AsyncMock(side_effect=[reply(HISTORY), reply(PREFIX)])
        self.assertEqual(await generate_summary(plan, model), HISTORY + "\n\n---\n\n" + PREFIX)
        history, prefix = model.await_args_list
        self.assertEqual(payload(history)["previous_summary"], "旧目标")
        self.assertNotIn("读文件", str(history))
        self.assertNotIn("旧目标", str(prefix))
        self.assertEqual(payload(prefix)["messages"], [self.messages[3]])
        for call in (history, prefix):
            self.assertNotIn("abcdefgh", str(call))
            self.assertFalse(call.kwargs["allow_tools"])

    async def test_only_turn_prefix_uses_one_request(self):
        for previous in (None, HISTORY):
            plan = prepare_compaction(self.messages[3:], keep_recent_tokens=2, previous_summary=previous)
            model = AsyncMock(return_value=reply(PREFIX))
            expected = HISTORY + "\n\n---\n\n" + PREFIX if previous else PREFIX
            self.assertEqual(await generate_summary(plan, model), expected)
            model.assert_awaited_once()

    async def test_transcript_keeps_tool_ids_arguments_and_results_but_omits_image_data(self):
        self.messages[1]["content"].append({"type": "image", "mime_type": "image/png", "data": "BIG_IMAGE"})
        self.messages.append(text("user", "继续"))
        plan = prepare_compaction(self.messages, keep_recent_tokens=2)
        model = AsyncMock(return_value=reply(HISTORY))
        await generate_summary(plan, model)
        data = payload(model.await_args)["messages"]
        self.assertNotIn("BIG_IMAGE", str(data))
        self.assertIn("image/png", str(data))
        self.assertEqual(data[-2]["content"], self.messages[-3]["content"])
        self.assertEqual(data[-1], self.messages[-2])

    async def test_adapter_omits_tools_for_summary_and_keeps_them_for_normal_chat(self):
        message = SimpleNamespace(content=HISTORY, tool_calls=[])
        choice = SimpleNamespace(message=message, finish_reason="stop")
        create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        model = OpenAIChatModel(client, "demo", tool_definitions=[{"name": "read"}])
        self.assertEqual(await generate_summary(self.whole, model), HISTORY)
        await model([text("user", "继续")])
        summary, normal = create.await_args_list
        self.assertNotIn("tools", summary.kwargs)
        self.assertIsInstance(summary.kwargs["messages"][1]["content"], str)
        self.assertIn("tools", normal.kwargs)

    async def test_rejects_invalid_or_incomplete_replies(self):
        bad = [
            reply(HISTORY, reason) for reason in ("aborted", "error", "length", "tool_use", None)
        ] + [
            reply(" "), reply("随便聊聊"), reply(HISTORY.replace("只读", "")),
            reply(HISTORY.replace("## 目标", "## 进展")), reply(HISTORY + "\n## 目标\n重复"),
            {**reply(HISTORY), "content": [*reply(HISTORY)["content"], {"type": "tool_call"}]},
            {}, {"role": "assistant", "stop_reason": "stop", "content": []},
        ]
        for response in bad:
            with self.subTest(response=response), self.assertRaises(SummaryError):
                await generate_summary(self.whole, AsyncMock(return_value=response))

    async def test_prefix_failure_does_not_return_partial_summary_or_change_plan(self):
        before = deepcopy(self.split)
        model = AsyncMock(side_effect=[reply(HISTORY), reply("不完整", "length")])
        with self.assertRaises(SummaryError):
            await generate_summary(self.split, model)
        self.assertEqual(before, self.split)

    async def test_budget_covers_summary_instructions(self):
        model = AsyncMock()
        with self.assertRaises(ContextBudgetExceeded):
            await generate_summary(self.whole, model, context_budget=ContextBudget(32, 16))
        model.assert_not_awaited()

    async def test_transport_error_and_cancellation(self):
        with self.assertRaises(SummaryError):
            await generate_summary(self.whole, AsyncMock(side_effect=ConnectionError("offline")))
        with self.assertRaises(asyncio.CancelledError):
            await generate_summary(self.whole, AsyncMock(side_effect=asyncio.CancelledError()))
