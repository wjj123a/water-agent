import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from app import run_prompt


def make_client(create):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        close=AsyncMock(),
    )


class RunPromptTests(unittest.IsolatedAsyncioTestCase):
    async def test_creates_client_runs_prompt_and_closes_client(self):
        reply = SimpleNamespace(content="Hello!", tool_calls=None)
        choice = SimpleNamespace(message=reply, finish_reason="stop")
        create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
        client = make_client(create)
        factory = Mock(return_value=client)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}, clear=True):
            history = await run_prompt(
                "Say hello.", "test-model", client_factory=factory, base_url="https://example.invalid/v1"
            )

        factory.assert_called_once_with(api_key="fake-key", base_url="https://example.invalid/v1")
        create.assert_awaited_once_with(
            model="test-model",
            messages=[{"role": "user", "content": "Say hello."}],
        )
        self.assertEqual(history, [
            {"role": "user", "content": [{"type": "text", "text": "Say hello."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Hello!"}], "stop_reason": "stop"},
        ])
        client.close.assert_awaited_once()

    async def test_closes_client_when_run_is_cancelled(self):
        create = AsyncMock(side_effect=asyncio.CancelledError())
        client = make_client(create)
        factory = Mock(return_value=client)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}, clear=True):
            with self.assertRaises(asyncio.CancelledError):
                await run_prompt("Say hello.", "test-model", client_factory=factory)

        create.assert_awaited_once()
        client.close.assert_awaited_once()
