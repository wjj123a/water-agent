import unittest
from collections import deque
from copy import deepcopy

from agent.loop import run_agent


class ScriptedModel:
    def __init__(self, *replies):
        self.replies = deque(replies)
        self.requests = []

    async def __call__(self, messages):
        self.requests.append(deepcopy(messages))
        if not self.replies:
            raise AssertionError("The agent requested an extra model reply")
        return self.replies.popleft()


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_stops_after_a_text_reply(self):
        user = {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
        final = {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]}
        model = ScriptedModel(final)

        history = await run_agent([user], model, {})

        self.assertEqual(model.requests, [[user]])
        self.assertEqual(history, [user, final])

    async def test_executes_a_tool_and_sends_its_result_to_the_model(self):
        user = {"role": "user", "content": [{"type": "text", "text": "What is 2 + 3?"}]}
        assistant = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me calculate that."},
                {
                    "type": "tool_call",
                    "id": "call-1",
                    "name": "add",
                    "arguments": {"left": 2, "right": 3},
                },
            ],
        }
        final = {"role": "assistant", "content": [{"type": "text", "text": "The result is 5."}]}
        model = ScriptedModel(assistant, final)
        tool_arguments = []

        async def add(left, right):
            tool_arguments.append((left, right))
            return [{"type": "text", "text": str(left + right)}]

        initial_history = [user]
        history = await run_agent(initial_history, model, {"add": add})

        result = {
            "role": "tool_result",
            "tool_call_id": "call-1",
            "tool_name": "add",
            "content": [{"type": "text", "text": "5"}],
            "is_error": False,
        }
        self.assertEqual(tool_arguments, [(2, 3)])
        self.assertEqual(model.requests, [[user], [user, assistant, result]])
        self.assertEqual(history, [user, assistant, result, final])
        self.assertEqual(initial_history, [user])

    async def test_sends_an_error_result_for_an_unregistered_tool(self):
        user = {"role": "user", "content": [{"type": "text", "text": "Check the file."}]}
        assistant = {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_call",
                    "id": "call-2",
                    "name": "read",
                    "arguments": {"path": "note.txt"},
                },
            ],
        }
        final = {"role": "assistant", "content": [{"type": "text", "text": "I could not read it."}]}
        model = ScriptedModel(assistant, final)

        history = await run_agent([user], model, {})

        self.assertEqual(len(history), 4)
        result = history[2]
        self.assertEqual(result["role"], "tool_result")
        self.assertEqual(result["tool_call_id"], "call-2")
        self.assertEqual(result["tool_name"], "read")
        self.assertIs(result["is_error"], True)
        self.assertEqual(result["content"][0]["type"], "text")
        self.assertTrue(result["content"][0]["text"].strip())
        self.assertEqual(model.requests, [[user], [user, assistant, result]])
        self.assertEqual(history, [user, assistant, result, final])
