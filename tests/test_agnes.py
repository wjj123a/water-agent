import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.cli import main
from water_agent.providers.openai_client import create_openai_client


class AgnesTests(unittest.TestCase):
    def test_agnes_uses_domestic_endpoint_and_its_own_key(self):
        reply = SimpleNamespace(content="完成", tool_calls=None)
        choice = SimpleNamespace(message=reply, finish_reason="stop")
        create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock(),
        )
        factory = Mock(return_value=client)
        with (
            TemporaryDirectory() as cwd,
            patch.object(Path, "home", return_value=Path(cwd)),
            patch.dict(os.environ, {"AGNES_API_KEY": "fake-agnes", "OPENAI_API_KEY": "fake-other"}),
            redirect_stdout(io.StringIO()) as output,
        ):
            status = main(["--agnes", "你好", "--cwd", cwd, "--no-tools", "-nc"], client_factory=factory)
        self.assertEqual(status, 0)
        self.assertEqual(output.getvalue(), "完成\n")
        factory.assert_called_once_with(api_key="fake-agnes", base_url="https://api.agnes-ai.cn/v1")
        self.assertEqual(create.await_args.kwargs["model"], "agnes-2.5-flash")
        client.close.assert_awaited_once()

    def test_credentials_do_not_fall_back_across_services(self):
        factory = Mock()
        with patch.dict(os.environ, {"OPENAI_API_KEY": "other"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "AGNES_API_KEY"):
                create_openai_client(factory, base_url="https://api.agnes-ai.cn/v1/")
        with patch.dict(os.environ, {"AGNES_API_KEY": "fake-agnes"}, clear=True):
            for url in (None, "https://api.agnes-ai.cn.example.invalid/v1", "http://api.agnes-ai.cn/v1"):
                with self.subTest(url=url), self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                    create_openai_client(factory, base_url=url)
        factory.assert_not_called()

    def test_agnes_cannot_be_redirected_to_another_base_url(self):
        factory = Mock()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main(["--agnes", "--base-url", "https://example.invalid", "你好"], client_factory=factory)
        self.assertEqual(error.exception.code, 2)
        factory.assert_not_called()
