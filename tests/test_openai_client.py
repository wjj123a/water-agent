import os
import unittest
from unittest.mock import Mock, patch

from water_agent.providers.openai_client import create_openai_client


class OpenAIClientTests(unittest.TestCase):
    def test_creates_client_using_default_api_key_environment_variable(self):
        client = object()
        factory = Mock(return_value=client)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-default-key"}, clear=True):
            result = create_openai_client(factory)

        self.assertIs(result, client)
        factory.assert_called_once_with(api_key="fake-default-key")

    def test_custom_environment_variable_and_base_url_are_passed_to_factory(self):
        factory = Mock()
        environment = {"OPENAI_API_KEY": "fake-default-key", "MODEL_API_KEY": "fake-custom-key"}

        with patch.dict(os.environ, environment, clear=True):
            create_openai_client(
                factory,
                api_key_env="MODEL_API_KEY",
                base_url="https://example.invalid/v1",
            )

        factory.assert_called_once_with(api_key="fake-custom-key", base_url="https://example.invalid/v1")

    def test_missing_or_blank_api_key_fails_before_client_creation(self):
        factory = Mock()

        for environment in ({}, {"MODEL_API_KEY": " \t"}):
            with self.subTest(has_key="MODEL_API_KEY" in environment):
                with patch.dict(os.environ, environment, clear=True):
                    with self.assertRaisesRegex(RuntimeError, "MODEL_API_KEY"):
                        create_openai_client(factory, api_key_env="MODEL_API_KEY")

        factory.assert_not_called()
