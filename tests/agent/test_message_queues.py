import asyncio
import unittest
from copy import deepcopy

from water_agent.agent.loop import run_agent
from water_agent.coding_agent.session.session import AgentSession


def text(role, value):
    return {"role": role, "content": [{"type": "text", "text": value}]}


def read_files(*names):
    return {"role": "assistant", "content": [
        {"type": "tool_call", "id": name, "name": "read", "arguments": {"path": name}}
        for name in names
    ]}


class ScriptedModel:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    async def __call__(self, history):
        self.requests.append(deepcopy(history))
        return next(self.replies)


class MessageQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_running_tool_accepts_both_queues_and_follow_up_waits_for_final_answer(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def read(path):
            started.set()
            await release.wait()
            return [{"type": "text", "text": path}]

        answer = text("assistant", "已检查配置")
        summary = text("assistant", "摘要")
        model = ScriptedModel(read_files("a", "b"), read_files("config"), answer, summary)
        session = AgentSession(model, {"read": read})
        task = asyncio.create_task(session.prompt("检查项目"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            session.follow_up("完成后写摘要")
            session.steer("只看配置文件")
            self.assertEqual(len(model.requests), 1)
        finally:
            release.set()
            history = await asyncio.wait_for(task, timeout=2)
        first, second, third, fourth = model.requests
        self.assertEqual(first, [text("user", "检查项目")])
        self.assertEqual([m["tool_call_id"] for m in second[2:4]], ["a", "b"])
        self.assertEqual(second[4:], [text("user", "只看配置文件")])
        self.assertEqual(third[-1]["tool_call_id"], "config")
        self.assertEqual(fourth, [*third, answer, text("user", "完成后写摘要")])
        self.assertEqual(history, [*fourth, summary])
        self.assertEqual(session.messages, history)

    async def test_parallel_results_are_complete_before_steering_is_taken(self):
        pending = []
        second_done = asyncio.Event()

        async def read(path):
            if path == "a":
                await second_done.wait()
            else:
                pending.append(text("user", "检查配置"))
                second_done.set()
            return [{"type": "text", "text": path}]

        model = ScriptedModel(read_files("a", "b"), text("assistant", "完成"))
        async with asyncio.timeout(2):
            await run_agent(
                [], model, {"read": read}, tool_execution="parallel",
                get_steering_message=lambda: pending.pop(0) if pending else None,
            )
        request = model.requests[1]
        self.assertEqual([m["tool_call_id"] for m in request[1:3]], ["a", "b"])
        self.assertEqual(request[3:], [text("user", "检查配置")])

    async def test_each_queue_is_fifo_and_delivers_one_message_per_request(self):
        model = ScriptedModel(*(text("assistant", str(i)) for i in range(4)))
        session = AgentSession(model, {})
        session.follow_up("后续一")
        session.steer("引导一")
        session.follow_up("后续二")
        session.steer("引导二")
        self.assertEqual(model.requests, [])
        await session.prompt("开始")
        self.assertEqual(model.requests[0], [text("user", "开始"), text("user", "引导一")])
        self.assertEqual([req[-1] for req in model.requests], [
            text("user", value) for value in ("引导一", "引导二", "后续一", "后续二")
        ])

    async def test_reset_discards_both_queues(self):
        model = ScriptedModel(text("assistant", "收到"))
        session = AgentSession(model, {})
        session.steer("旧引导")
        session.follow_up("旧任务")
        session.reset()
        await session.prompt("新任务")
        self.assertEqual(model.requests, [[text("user", "新任务")]])

    async def test_steering_during_follow_up_takes_priority_over_next_follow_up(self):
        requests = []

        async def model(history):
            requests.append(deepcopy(history))
            if len(requests) == 2:
                session.steer("只总结第一章")
            return text("assistant", "完成")

        session = AgentSession(model, {})
        session.follow_up("总结")
        session.follow_up("翻译")
        await session.prompt("读文件")
        self.assertEqual([req[-1] for req in requests], [
            text("user", value) for value in ("读文件", "总结", "只总结第一章", "翻译")
        ])

    async def test_cancelling_a_waiting_tool_clears_queued_input(self):
        started = asyncio.Event()

        async def read(path):
            started.set()
            await asyncio.Event().wait()

        model = ScriptedModel(read_files("a"), text("assistant", "完成"))
        session = AgentSession(model, {"read": read})
        task = asyncio.create_task(session.prompt("原任务"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            session.steer("旧引导")
            session.follow_up("旧后续")
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        await session.prompt("新任务")
        self.assertEqual(model.requests[1:], [[text("user", "新任务")]])

    async def test_failed_or_cancelled_run_never_sends_leftovers_to_the_next_task(self):
        for reason in ("error", "aborted", "exception", "cancelled"):
            with self.subTest(reason=reason):
                requests = []

                async def model(history):
                    requests.append(deepcopy(history))
                    if len(requests) == 1:
                        session.steer("旧引导")
                        session.follow_up("旧任务")
                        if reason == "exception":
                            raise RuntimeError("连接失败")
                        if reason == "cancelled":
                            raise asyncio.CancelledError()
                        return {"role": "assistant", "content": [], "stop_reason": reason}
                    return text("assistant", "完成")

                session = AgentSession(model, {})
                if reason in ("error", "aborted"):
                    await session.prompt("开始")
                else:
                    expected = RuntimeError if reason == "exception" else asyncio.CancelledError
                    with self.assertRaises(expected):
                        await session.prompt("开始")
                self.assertEqual(len(requests), 1)
                before = deepcopy(session.messages)
                await session.prompt("新任务")
                self.assertEqual(requests[1:], [[*before, text("user", "新任务")]])
