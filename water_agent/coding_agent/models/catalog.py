"""从目录或带提供商前缀的名称解析模型，不创建客户端或读取密钥。"""

from dataclasses import dataclass, replace

from water_agent.ai.models import CHAT_API, ModelSpec, normalize_model_input
from water_agent.ai.providers.transport import PROVIDERS

from .clients import known_provider
from .custom_providers import CustomProviders, custom_id


@dataclass
class ModelCatalog:
    initial_name: str
    default_provider: str
    models: dict[str, ModelSpec] | None
    inputs: dict[str, list[str]]
    custom: CustomProviders
    extension_providers: set[str]

    @property
    def candidates(self) -> list[str]:
        return list(dict.fromkeys([self.initial_name, *self.inputs]))

    def describe(self, name: str) -> ModelSpec:
        if self.models is not None:
            if name not in self.models:
                raise ValueError(f"未知模型 {name}，可选模型：{', '.join(self.models)}")
            spec = self.models[name]
        else:
            provider, separator, local_name = name.partition("::")
            if not separator:
                provider, local_name = self.default_provider, name
            if custom_id(provider):
                return self.custom.describe(provider, local_name)
            if (
                name not in self.candidates
                and provider not in self.extension_providers
                and not (separator and known_provider(provider))
            ):
                raise ValueError(f"未知模型 {name}，可选模型：{', '.join(self.candidates)}")
            if provider in ("openai", "agnes"):
                protocol = CHAT_API
            elif provider in self.extension_providers:
                protocol = "custom"
            else:
                protocol = next(
                    (api for api, providers in PROVIDERS.items() if provider in providers), "custom"
                )
            spec = ModelSpec(provider, local_name, protocol)
        if name in self.inputs:
            spec = replace(spec, input_types=normalize_model_input(self.inputs[name]))
        return spec

    def available(self) -> dict[str, ModelSpec]:
        if self.models is not None:
            return {name: self.describe(name) for name in self.models}
        # 恢复时的自定义连接可能已被移除。模型选择器单独加载当前可用的用户连接。
        return {n: self.describe(n) for n in self.candidates if not custom_id(n.partition("::")[0])}
