"""通用模型接口。"""

from water_agent.ai.messages import Message, validate_message
from water_agent.ai.models import ModelSpec
from water_agent.ai.options import ModelOptions
from water_agent.ai.registry import ModelRegistry, RegisteredModel
from water_agent.ai.usage import TokenPrices

__all__ = [
    "Message",
    "validate_message",
    "ModelSpec",
    "ModelOptions",
    "ModelRegistry",
    "RegisteredModel",
    "TokenPrices",
]
