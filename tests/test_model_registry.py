import unittest
from unittest.mock import AsyncMock

from agent.loop import run_agent
from providers.model_registry import ModelRegistry


class ModelRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def test_selects_adapter_by_provider_and_model_name(self):
        reply = {
            "role": "assistant",
            "content": [{"type": "text", "text": "From the selected model."}],
            "stop_reason": "stop",
        }
        selected = AsyncMock(return_value=reply)
        other_provider = AsyncMock()
        other_model = AsyncMock()
        registry = ModelRegistry()
        registry.register("openai", "test-mini", selected)
        registry.register("local", "test-mini", other_provider)
        registry.register("openai", "test-large", other_model)

        model = registry.get_model("openai", "test-mini")
        self.assertIs(model, selected)
        self.assertIs(registry.get_model("local", "test-mini"), other_provider)
        self.assertIs(registry.get_model("openai", "test-large"), other_model)

        user = {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
        history = await run_agent([user], model, {})

        self.assertEqual(history, [user, reply])
        selected.assert_awaited_once()
        other_provider.assert_not_awaited()
        other_model.assert_not_awaited()

    def test_rejects_an_unknown_provider_or_model_name(self):
        registry = ModelRegistry()
        registry.register("openai", "test-mini", AsyncMock())

        for provider, model_name in (("local", "test-mini"), ("openai", "missing-model")):
            with self.subTest(provider=provider, model_name=model_name):
                with self.assertRaises(KeyError) as error:
                    registry.get_model(provider, model_name)
                self.assertIn(provider, str(error.exception))
                self.assertIn(model_name, str(error.exception))
