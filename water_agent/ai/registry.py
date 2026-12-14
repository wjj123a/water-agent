from collections.abc import Callable
from dataclasses import dataclass

from water_agent.ai.models import CHAT_API, ModelSpec, require_image_input


@dataclass(frozen=True)
class RegisteredModel:
    spec: ModelSpec
    adapter: Callable

    async def __call__(self, messages: list[dict], **options) -> dict:
        return await self.adapter(messages, **options)


class ModelRegistry:
    def __init__(self) -> None:
        self.model_registry: dict[tuple[str, str, str], RegisteredModel] = {}

    def register(
        self, provider: str, model_name: str, adapter: Callable, *, input=("text",), api: str = CHAT_API,
        context_window: int | None = None, max_output_tokens: int | None = None,
    ) -> None:
        self.register_spec(ModelSpec(provider, model_name, api, input, context_window, max_output_tokens), adapter)

    def register_spec(self, spec: ModelSpec, adapter: Callable) -> None:
        if not callable(adapter):
            raise ValueError(f"提供方 {spec.provider} 未返回可调用的模型适配器")
        self.model_registry[spec.provider, spec.model_id, spec.api] = RegisteredModel(spec, adapter)

    def get_spec(self, provider: str, model_name: str, *, api: str = CHAT_API) -> ModelSpec:
        return self.model_registry[provider, model_name, api].spec

    def supports_images(self, provider: str, model_name: str, *, api: str = CHAT_API) -> bool:
        return "image" in self.get_spec(provider, model_name, api=api).input_types

    def contains(self, provider: str, model_name: str, *, api: str = CHAT_API) -> bool:
        return (provider, model_name, api) in self.model_registry

    def get_model(self, provider: str, model_name: str, *, api: str = CHAT_API, require_images: bool = False):
        entry = self.model_registry[provider, model_name, api]
        if require_images:
            require_image_input(model_name, entry.spec.input_types)
        return entry.adapter
