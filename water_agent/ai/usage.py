"""模型单价和单次用量的来源标记。"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import ModelSpec


def is_valid_amount(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < math.inf


@dataclass(frozen=True)
class TokenPrices:
    """美元 / 百万 token。未登记的价格和明确的零价分开处理。"""

    input: float | None = None
    output: float | None = None
    cache_read: float | None = None
    cache_write: float | None = None

    def __post_init__(self) -> None:
        if any(rate is not None and not is_valid_amount(rate) for rate in asdict(self).values()):
            raise ValueError("模型单价必须为非负有限数字")


@dataclass(frozen=True)
class UsageContext:
    provider: str
    model_id: str
    api: str
    tools_hash: str
    system_hash: str


def build_usage_context(model: ModelSpec, tools: list[dict] | None, messages: list[dict]) -> UsageContext:
    def digest(value: list[dict]) -> str:
        data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return sha256(data.encode("utf-8")).hexdigest()

    system = [m for m in messages if m["role"] == "system"]
    return UsageContext(model.provider, model.model_id, model.api, digest(tools or []), digest(system))


def calculate_context_tokens(usage: dict | None) -> int:
    """读取适配器返回的单次用量。无可信数据时返回 0。"""
    if not isinstance(usage, dict):
        return 0
    total = usage.get("total_tokens")
    if total is not None:
        if type(total) is not int or total < 0:
            return 0
        if total > 0:
            return total

    inputs = usage.get("input_tokens", 0)
    outputs = usage.get("output_tokens", 0)
    if type(inputs) is not int or type(outputs) is not int or inputs < 0 or outputs < 0:
        return 0
    return inputs + outputs
