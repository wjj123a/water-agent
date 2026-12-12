import unittest
from unittest.mock import AsyncMock

from water_agent.agent.loop import run_agent
from water_agent.providers.model_registry import ModelRegistry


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

    def test_image_capability_is_scoped_to_provider_and_model(self):
        registry = ModelRegistry()
        vision = AsyncMock()
        inputs = ["text", "image"]
        registry.register("openai", "demo", vision, input=inputs)
        registry.register("local", "demo", AsyncMock())
        registry.register("openai", "other", AsyncMock(), input=["text"])
        inputs.clear()

        self.assertTrue(registry.supports_images("openai", "demo"))
        self.assertIs(registry.get_model("openai", "demo", require_images=True), vision)
        self.assertFalse(registry.supports_images("openai", "other"))
        self.assertFalse(registry.supports_images("local", "demo"))
        with self.assertRaises(KeyError):
            registry.supports_images("local", "missing")

    def test_reregister_replaces_both_adapter_and_capabilities(self):
        registry = ModelRegistry()
        registry.register("openai", "demo", AsyncMock(), input=["text", "image"])
        replacement = AsyncMock()
        registry.register("openai", "demo", replacement)
        self.assertIs(registry.get_model("openai", "demo"), replacement)
        self.assertFalse(registry.supports_images("openai", "demo"))
        with self.assertRaisesRegex(ValueError, "demo.*图片"):
            registry.get_model("openai", "demo", require_images=True)
        replacement.assert_not_called()

    def test_invalid_input_keeps_previous_registration(self):
        registry = ModelRegistry()
        original = AsyncMock()
        registry.register("local", "demo", original)
        for value in (None, [], "text,image", ["image"], ["text", "audio"], ["text", 1]):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    registry.register("local", "demo", AsyncMock(), input=value)
                self.assertIs(registry.get_model("local", "demo"), original)
