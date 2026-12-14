"""模型协议、输入能力及适配器注册。模型名称与远端 ID 可以不同。"""

from collections.abc import Callable
from dataclasses import dataclass

from water_agent.usage import TokenPrices
from .options import LEVELS


CHAT_API = "openai-completions"


def normalize_model_input(modalities: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """文本是当前对话的基础输入，图片是可选能力。"""
    if (
        not isinstance(modalities, (list, tuple))
        or "text" not in modalities
        or any(item not in ("text", "image") for item in modalities)
    ):
        raise ValueError('模型输入能力必须是 ["text"] 或 ["text", "image"]')
    return ("text", "image") if "image" in modalities else ("text",)


def require_image_input(model_name: str, modalities: tuple[str, ...]) -> None:
    if "image" not in modalities:
        raise ValueError(f"模型 {model_name} 未声明支持图片输入")


def _check_name(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or not value.isprintable():
        raise ValueError(f"{field} 必须为非空名称，不能包含控制字符或首尾空白")


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model_id: str
    api: str
    input_types: tuple[str, ...] = ("text",)
    context_window: int | None = None
    max_output_tokens: int | None = None
    thinking_levels: tuple[str, ...] = ()
    thinking_mode: str | None = None
    pricing: TokenPrices | dict | None = None

    def __post_init__(self) -> None:
        for field in ("provider", "model_id", "api"):
            _check_name(getattr(self, field), field)
        object.__setattr__(self, "input_types", normalize_model_input(self.input_types))
        if not isinstance(self.thinking_levels, (list, tuple)) or any(v not in LEVELS for v in self.thinking_levels):
            raise ValueError("thinking_levels 必须为支持的推理等级列表")
        object.__setattr__(self, "thinking_levels", tuple(self.thinking_levels))
        if self.thinking_mode not in (None, "adaptive", "budget"):
            raise ValueError("thinking_mode 必须为 adaptive 或 budget")
        if isinstance(self.pricing, dict):
            try:
                object.__setattr__(self, "pricing", TokenPrices(**self.pricing))
            except TypeError:
                raise ValueError("pricing 包含未知单价") from None
        elif self.pricing is not None and not isinstance(self.pricing, TokenPrices):
            raise ValueError("pricing 必须是单价对象")
        for field in ("context_window", "max_output_tokens"):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{field} 必须为正整数")
        if self.context_window and self.max_output_tokens and self.max_output_tokens > self.context_window:
            raise ValueError("max_output_tokens 不能大于 context_window")


def parse_models(models: object) -> dict[str, ModelSpec] | None:
    """None 保留旧版动态名称。显式目录（包括空目录）只允许其中列出的名称。"""
    if models is None:
        return None
    if not isinstance(models, dict):
        raise ValueError("models 必须是以名称为键的对象")
    catalog = {}
    for name, spec in models.items():
        _check_name(name, "models 的名称")
        if isinstance(spec, ModelSpec):
            catalog[name] = spec
            continue
        if not isinstance(spec, dict):
            raise ValueError(f"models[{name!r}] 必须是模型描述对象")
        try:
            catalog[name] = ModelSpec(**spec)
        except TypeError as error:
            raise ValueError(f"models[{name!r}] 需要 provider、model_id、api，且不能含未知字段") from error
        except ValueError as error:
            raise ValueError(f"models[{name!r}] 无效，{error}") from error
    return catalog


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
