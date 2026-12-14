import asyncio
import os
import sys
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

from water_agent.coding_agent.modes.interactive import run_interactive
from water_agent.coding_agent.session.session import AgentSession


def answer(value):
    return {"role": "assistant", "content": [{"type": "text", "text": value}]}


class AsyncInteractiveTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.lines = asyncio.Queue()
        self.output = []
        self.changed = asyncio.Event()
        self.readers = 0
        self.max_readers = 0

    async def read_line(self, prompt):
        self.readers += 1
        self.max_readers = max(self.max_readers, self.readers)
        try:
            value = await self.lines.get()
            if value is None:
                raise EOFError
            return value
        finally:
            self.readers -= 1

    def write(self, value):
        self.output.append(value)
        self.changed.set()

    async def wait_for_output(self, value):
        async with asyncio.timeout(3):
            while value not in "".join(self.output):
                self.changed.clear()
                await self.changed.wait()

    def start(self, session, *, stream=False):
        task = asyncio.create_task(run_interactive(
            session, read_line=self.read_line, write_line=self.write,
            write_chunk=self.write if stream else None,
        ))
        self.addAsyncCleanup(self.stop, task)
        return task

    async def stop(self, task):
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(self.readers, 0)
        self.assertEqual(self.max_readers, 1)

    async def test_queue_messages_while_tool_runs_and_keep_reading_after_completion(self):
        started, release = asyncio.Event(), asyncio.Event()
        requests = []

        async def read():
            started.set()
            await release.wait()
            return [{"type": "text", "text": "读取结果"}]

        async def model(history):
            requests.append(deepcopy(history))
            if len(requests) == 1:
                return {"role": "assistant", "content": [{
                    "type": "tool_call", "id": "a", "name": "read", "arguments": {},
                }]}
            return answer(["检查完成", "摘要完成", "下一题完成"][len(requests) - 2])

        task = self.start(AgentSession(model, {"read": read}))
        self.lines.put_nowait("检查项目")
        await asyncio.wait_for(started.wait(), 2)
        self.lines.put_nowait("/follow 写摘要")
        self.lines.put_nowait("只看配置")
        await self.wait_for_output("已加入引导队列")
        self.assertIn("已加入后续队列", "".join(self.output))
        self.assertEqual(len(requests), 1)
        release.set()
        await self.wait_for_output("摘要完成")
        self.assertEqual(requests[1][-2]["tool_call_id"], "a")
        self.assertEqual(requests[1][-1]["content"][0]["text"], "只看配置")
        self.assertEqual(requests[2][-1]["content"][0]["text"], "写摘要")
        self.assertEqual("".join(self.output).count("检查完成"), 1)
        self.lines.put_nowait("下一题")
        await self.wait_for_output("下一题完成")
        self.lines.put_nowait("/exit")
        await asyncio.wait_for(task, 2)

    async def test_cancel_stream_then_reuse_session_without_pending_input(self):
        stopped = asyncio.Event()
        requests = []

        async def model(history, *, on_text_delta):
            requests.append(deepcopy(history))
            if len(requests) == 1:
                on_text_delta("部分内容")
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            on_text_delta("已恢复")
            return answer("已恢复")

        task = self.start(AgentSession(model, {}, model_name="demo"), stream=True)
        self.lines.put_nowait("耗时任务")
        await self.wait_for_output("部分内容")
        for command in ("/new", "/model other", "/model", "/steer 调整", "/follow 后续", "/cancel"):
            self.lines.put_nowait(command)
        await self.wait_for_output("当前任务已取消")
        self.assertTrue(stopped.is_set())
        self.assertIn("当前模型：demo", self.output)
        self.assertNotIn("已开始新会话。", self.output)
        self.lines.put_nowait("新问题")
        await self.wait_for_output("已恢复")
        self.lines.put_nowait("/exit")
        await asyncio.wait_for(task, 2)
        self.assertEqual(requests[1:], [[{"role": "user", "content": [{"type": "text", "text": "新问题"}]}]])
        self.assertEqual("".join(self.output).count("已恢复"), 1)

    async def test_non_streaming_answer_is_printed_before_follow_up_finishes(self):
        started, release = asyncio.Event(), asyncio.Event()
        follow_up_started = asyncio.Event()

        async def model(history):
            if len(history) == 1:
                started.set()
                await release.wait()
                return answer("第一条已完成")
            follow_up_started.set()
            await asyncio.Event().wait()

        task = self.start(AgentSession(model, {}))
        self.lines.put_nowait("原问题")
        await asyncio.wait_for(started.wait(), 2)
        self.lines.put_nowait("/follow 后续任务")
        await self.wait_for_output("已加入后续队列")
        release.set()
        await asyncio.wait_for(follow_up_started.wait(), 2)
        self.assertEqual(self.output.count("Agent：第一条已完成"), 1)
        self.lines.put_nowait("/exit")
        await asyncio.wait_for(task, 2)

    async def test_live_stdin_pipe_can_cancel_before_eof(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def model(history):
            started.set()
            await release.wait()
            return answer("不应显示")

        reader, writer = os.pipe()
        with (
            os.fdopen(reader, encoding="utf-8") as source,
            os.fdopen(writer, "w", encoding="utf-8") as sink,
            patch.object(sys, "stdin", source),
            redirect_stdout(StringIO()),
        ):
            task = asyncio.create_task(run_interactive(AgentSession(model, {}), write_line=self.write))
            try:
                print("读文件", file=sink, flush=True)
                await asyncio.wait_for(started.wait(), 2)
                print("/cancel", file=sink, flush=True)
                await self.wait_for_output("当前任务已取消")
                self.assertNotIn("Agent：不应显示", self.output)
            finally:
                release.set()
                print("/exit", file=sink, flush=True)
                await asyncio.wait_for(task, 2)

    async def test_cancel_tool_waits_for_cleanup_and_accepts_next_input(self):
        stopped = asyncio.Event()

        async def read():
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                stopped.set()

        async def model(history):
            if stopped.is_set():
                return answer("新任务完成")
            return {"role": "assistant", "content": [{
                "type": "tool_call", "id": "r", "name": "read", "arguments": {},
            }]}

        task = self.start(AgentSession(model, {"read": read}))
        self.lines.put_nowait("读文件")
        await self.wait_for_output("[执行中] read")
        self.lines.put_nowait("/cancel")
        await self.wait_for_output("当前任务已取消")
        self.assertTrue(stopped.is_set())
        self.assertIn("[已取消] read", self.output)
        self.lines.put_nowait("新任务")
        await self.wait_for_output("新任务完成")
        self.lines.put_nowait("/exit")
        await asyncio.wait_for(task, 2)

    async def test_exit_eof_and_outer_cancellation_release_running_task(self):
        for command in ("/exit", None, "outer"):
            with self.subTest(command=command):
                started, stopped = asyncio.Event(), asyncio.Event()

                async def model(history):
                    started.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        stopped.set()

                task = self.start(AgentSession(model, {}))
                self.lines.put_nowait("等待")
                await asyncio.wait_for(started.wait(), 2)
                if command == "outer":
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                else:
                    self.lines.put_nowait(command)
                    await asyncio.wait_for(task, 2)
                self.assertTrue(stopped.is_set())
                self.assertEqual(self.readers, 0)

    async def test_idle_commands_and_model_error_do_not_block_next_prompt(self):
        requests = []

        async def model(history):
            requests.append(history[-1]["content"][0]["text"])
            if len(requests) == 1:
                await asyncio.sleep(0)
                raise RuntimeError("请求中断")
            return answer("继续成功")

        task = self.start(AgentSession(model, {}))
        for command in ("/follow", "/steer", "/cancel", "/follow 第一问"):
            self.lines.put_nowait(command)
        await self.wait_for_output("错误：请求中断")
        self.lines.put_nowait("/steer 第二问")
        await self.wait_for_output("继续成功")
        self.lines.put_nowait("/exit")
        await asyncio.wait_for(task, 2)
        self.assertEqual(requests, ["第一问", "第二问"])
