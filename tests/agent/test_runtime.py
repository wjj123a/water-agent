import asyncio
import unittest
from unittest.mock import AsyncMock

from water_agent.agent import Agent
from water_agent.ai import validate_message


def message(role, text):
    return {"role": role, "content": [{"type": "text", "text": text}]}


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_hooks_do_not_require_a_workspace(self):
        class Hooks:
            validators = {"echo": lambda raw: {"text": raw["text"].strip()}}
            sequential_tools = {"echo"}

            def check_call(self, identity, arguments):
                if not arguments["text"]:
                    raise ValueError("empty")

            def process_result(self, identity, content, is_error):
                return content if is_error else [{"type": "text", "text": content[0]["text"].upper()}]

        call = {"type": "tool_call", "id": "t1", "name": "echo", "arguments": {"text": " hi "}}
        model = AsyncMock(
            side_effect=[{"role": "assistant", "content": [call]}, message("assistant", "done")]
        )
        echo = AsyncMock(return_value=[{"type": "text", "text": "hi"}])
        result = await Agent().run(
            [message("user", "test")],
            model,
            {"echo": echo},
            extensions=Hooks(),
            tool_execution="parallel",
        )
        echo.assert_awaited_once_with(text="hi")
        self.assertEqual(result[2]["tool_call_id"], "t1")
        self.assertEqual(result[2]["content"], [{"type": "text", "text": "HI"}])
        self.assertEqual(model.await_args.args[0][2], result[2])

    async def test_queue_and_history(self):
        engine = Agent()
        question = validate_message(message("user", "你好"))
        reply = message("assistant", "你好！")
        follow = message("user", "继续")
        engine.queue.follow_up(follow)
        events = []
        original = [question]
        answer = await engine.run(original, AsyncMock(return_value=reply), {}, on_event=events.append)
        self.assertEqual(answer, [question, reply, follow, reply])
        self.assertEqual(original, [question])
        self.assertEqual(events[0]["type"], "agent_start")
        self.assertEqual(events[-1]["type"], "agent_end")
        self.assertFalse(engine.running)

    async def test_cancellation_and_reentry(self):
        engine = Agent()
        started = asyncio.Event()

        async def model(messages):
            started.set()
            await asyncio.Event().wait()

        initial = [message("user", "hi")]
        task = asyncio.create_task(engine.run(initial, model, {}))
        await asyncio.wait_for(started.wait(), 2)
        with self.assertRaises(RuntimeError):
            await engine.run(initial, model, {})
        engine.queue.steer(message("user", "cancelled"))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        reply = message("assistant", "ok")
        self.assertEqual(await engine.run(initial, AsyncMock(return_value=reply), {}), initial + [reply])
