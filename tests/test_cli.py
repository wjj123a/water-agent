import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from main import main


def make_client_factory(create):
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        close=AsyncMock(),
    )
    return Mock(return_value=client)


class CliTests(unittest.TestCase):
    def test_prints_final_assistant_text(self):
        message = SimpleNamespace(content="Hello!", tool_calls=None)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
        factory = make_client_factory(create)
        stdout = io.StringIO()
        stderr = io.StringIO()

        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}, clear=True):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = main(
                    ["Say hello.", "--model", "test-model", "--base-url", "https://example.invalid/v1"],
                    client_factory=factory,
                )

        self.assertEqual(status, 0)
        self.assertEqual(stdout.getvalue(), "Hello!\n")
        self.assertEqual(stderr.getvalue(), "")
        factory.assert_called_once_with(api_key="fake-key", base_url="https://example.invalid/v1")
        create.assert_awaited_once_with(
            model="test-model", messages=[{"role": "user", "content": "Say hello."}]
        )

    def test_prints_model_error_to_stderr_and_returns_failure(self):
        create = AsyncMock(side_effect=ConnectionError("connection refused"))
        factory = make_client_factory(create)
        stdout = io.StringIO()
        stderr = io.StringIO()

        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}, clear=True):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = main(["Say hello.", "--model", "test-model"], client_factory=factory)

        self.assertEqual(status, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("connection refused", stderr.getvalue())
        create.assert_awaited_once()
