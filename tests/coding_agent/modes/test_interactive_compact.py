import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock

from water_agent.coding_agent.modes.interactive import run_interactive
from water_agent.coding_agent.modes.interactive.commands import parse_compact
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def answer(value):
    return {**text("assistant", value), "stop_reason": "stop"}


HISTORY = "## 目标\n检查 a.txt\n## 约束与偏好\n无\n## 进展\n已确认\n## 关键决策\n无\n## 下一步\n读取\n## 关键上下文\na.txt"
PREFIX = "## 本轮请求\n待命\n## 本轮进展\n无\n## 待处理\n无"


class InteractiveCompactTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = SessionStore.create(self.root / "demo.jsonl", cwd=self.root)
        for message in (text("user", "检查 a.txt"), answer("已确认"), text("user", "请待命"), answer("好的")):
            self.store.append_message(message)
        self.before = self.store.path.read_bytes()
        self.lines = asyncio.Queue()
        self.output = []
        self.changed = asyncio.Event()

    def start(self, model, *, stream=False):
        async def read(prompt):
            return await self.lines.get()

        def write(line):
            self.output.append(line)
            self.changed.set()

        session = AgentSession(model, {}, initial_store=self.store)
        task = asyncio.create_task(run_interactive(session, read_line=read, write_line=write,
                                                   write_chunk=write if stream else None))
        self.addAsyncCleanup(self.finish, task)

    async def finish(self, task):
        self.lines.put_nowait("/exit")
        await asyncio.wait_for(task, 2)

    async def send(self, line, expected):
        count = len(self.output)
        self.lines.put_nowait(line)
        async with asyncio.timeout(2):
            while expected not in "".join(self.output[count:]):
                self.changed.clear()
                await self.changed.wait()

    def test_parse_options(self):
        self.assertEqual(parse_compact("/compact"), (20000, None))
        self.assertEqual(parse_compact("/compact 保留 TODO 和路径"), (20000, "保留 TODO 和路径"))
        self.assertEqual(parse_compact("/compact --keep 5 保留 TODO"), (5, "保留 TODO"))

    async def test_no_op_and_bad_options_are_never_sent_to_model(self):
        model = AsyncMock()
        self.start(model)
        for option in ("--keep", "--keep -1", "--keep 0", "--keep 3.5", "--unknown"):
            await self.send("/compact " + option, "用法")
        await self.send("/compact", "无需压缩")
        model.assert_not_awaited()
        self.assertEqual(self.store.path.read_bytes(), self.before)

    async def test_focus_reaches_both_requests_and_only_compaction_node_is_saved(self):
        model = AsyncMock(side_effect=[answer(HISTORY), answer(PREFIX)])
        self.start(model, stream=True)
        await self.send("/compact --keep 2 重点保留路径", "压缩完成")
        self.assertEqual(model.await_count, 2)
        for call in model.await_args_list:
            self.assertIn("重点保留路径", str(call.args))
            self.assertNotIn("/compact", str(call.args))
            self.assertFalse(call.kwargs["allow_tools"])
        reopened = SessionStore.open_recent(self.root, cwd=self.root)
        self.assertEqual(len(reopened.get_messages()), 4)
        self.assertEqual(reopened.get_branch()[-1]["type"], "compaction")
        await self.send("/compact", "无需压缩")
        self.assertEqual(model.await_count, 2)

    async def test_queued_requests_use_new_context_and_follow_up_runs_once(self):
        release = asyncio.Event()
        requests = []

        async def model(messages, *, allow_tools=True):
            if not allow_tools:
                await release.wait()
                return answer(HISTORY)
            requests.append(messages.copy())
            return answer(f"回答{len(requests)}")

        self.start(model)
        await self.send("/compact --keep 5", "正在压缩")
        await self.send("/compact", "当前任务正在执行")
        await self.send("继续", "已排队")
        await self.send("/steer 只读", "已排队")
        await self.send("/follow 检查", "已排队")
        release.set()
        async with asyncio.timeout(2):
            while "回答2" not in "".join(self.output):
                self.changed.clear()
                await self.changed.wait()
        self.assertEqual(len(requests), 2)
        self.assertIn(HISTORY, requests[0][0]["content"][0]["text"])
        self.assertEqual(requests[0][-2:], [text("user", "继续"), text("user", "只读")])
        self.assertEqual(requests[1][-1], text("user", "检查"))
        self.assertNotIn("/compact", str(self.store.get_messages()))

    async def test_cancel_does_not_write_or_leak_queued_input(self):
        async def model(messages, *, allow_tools=True):
            if not allow_tools:
                await asyncio.Event().wait()
            return answer("恢复成功")

        self.start(model)
        await self.send("/compact --keep 5", "正在压缩")
        await self.send("不要发送", "已排队")
        await self.send("/cancel", "已取消")
        self.assertEqual(self.store.path.read_bytes(), self.before)
        await self.send("新问题", "恢复成功")
        self.assertNotIn("不要发送", str(self.store.get_messages()))
        self.assertEqual(len(self.store.get_messages()), 6)

    async def test_compaction_failure_leaves_original_context_available(self):
        original = self.store.get_messages()
        model = AsyncMock(side_effect=[answer("无效摘要"), answer("继续成功")])
        self.start(model)
        await self.send("/compact --keep 5", "压缩失败")
        self.assertEqual(self.store.path.read_bytes(), self.before)
        await self.send("继续", "继续成功")
        self.assertEqual(self.store.get_messages(), [*original, text("user", "继续"), answer("继续成功")])
        self.assertEqual(model.await_count, 2)

    async def test_queued_question_runs_on_original_history_after_summary_failure(self):
        release = asyncio.Event()
        requests = []
        original = self.store.get_messages()

        async def model(messages, *, allow_tools=True):
            if not allow_tools:
                await release.wait()
                return answer("无效摘要")
            requests.append(messages.copy())
            return answer("已恢复")

        self.start(model)
        await self.send("/compact --keep 5", "正在压缩")
        await self.send("请继续", "已排队")
        release.set()
        async with asyncio.timeout(2):
            while "已恢复" not in "".join(self.output):
                self.changed.clear()
                await self.changed.wait()
        self.assertIn("压缩失败", "".join(self.output))
        self.assertEqual(requests, [[*original, text("user", "请继续")]])

    async def test_busy_chat_rejects_compact_instead_of_steering(self):
        started = asyncio.Event()

        async def model(messages):
            started.set()
            await asyncio.Event().wait()

        self.start(model)
        self.lines.put_nowait("忙碌")
        await asyncio.wait_for(started.wait(), 2)
        await self.send("/compact", "当前任务正在执行")
        await self.send("/cancel", "已取消")
        self.assertEqual(self.store.path.read_bytes(), self.before)
