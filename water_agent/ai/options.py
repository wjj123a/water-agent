"""将统一的调用选项转换为所选协议允许的请求字段。"""

import math
import re
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from water_agent.ai.models import ModelSpec

LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh")
BUDGETS = {"minimal": 1024, "low": 1024, "medium": 4096, "high": 8192, "xhigh": 16384}


def number(value: object, field: str, maximum: float) -> None:
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not 0 <= value <= maximum or not math.isfinite(value)):
        raise ValueError(f"{field} 必须为 0 到 {maximum} 之间的有限数字")


@dataclass(frozen=True)
class ModelOptions:
    temperature: float | None = None
    top_p: float | None = None
    max_output_tokens: int | None = None
    thinking: str | None = None
    thinking_budget: int | None = None

    def __post_init__(self) -> None:
        if self.temperature is not None:
            number(self.temperature, "temperature", 2)
        if self.top_p is not None:
            number(self.top_p, "top_p", 1)
        for name in ("max_output_tokens", "thinking_budget"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} 必须为正整数")
        if self.thinking is not None and self.thinking not in LEVELS:
            raise ValueError("无效推理等级，可选 " + ", ".join(LEVELS))

    def merge(self, other: "ModelOptions | dict | None") -> "ModelOptions":
        if other is None:
            return self
        if isinstance(other, ModelOptions):
            other = {k: v for k, v in asdict(other).items() if v is not None}
        if not isinstance(other, dict):
            raise ValueError("model_options 必须是对象")
        if other.get("thinking") == "off" and "thinking_budget" not in other:
            other = {**other, "thinking_budget": None}
        try:
            return replace(self, **other)
        except TypeError:
            raise ValueError("model_options 包含未知参数") from None


def wire_options(spec: "ModelSpec", options: ModelOptions) -> dict:
    api = spec.api
    limit = options.max_output_tokens
    t, p = options.temperature, options.top_p
    level, budget = options.thinking, options.thinking_budget
    if all(v is None for v in (limit, t, p, level, budget)):
        return {}
    if limit and spec.max_output_tokens and limit > spec.max_output_tokens:
        raise ValueError("max_output_tokens 超出模型输出上限")
    if level and level not in spec.thinking_levels:
        raise ValueError(f"模型 {spec.model_id} 不支持推理等级 {level}")
    if budget and level in (None, "off"):
        raise ValueError("thinking_budget 需要启用推理等级")
    if api == "custom":
        raise ValueError("自定义协议未声明模型请求选项")
    if api == "openai-codex-responses" and (limit is not None or p is not None):
        raise ValueError("Codex 协议不支持 max_output_tokens 或 top_p")
    if api == "pi-messages" and p is not None:
        raise ValueError("Pi Messages 不支持 top_p")
    if api == "anthropic-messages" and (t is not None and (t > 1 or p is not None)):
        raise ValueError("Anthropic 的 temperature 不能超过 1 或与 top_p 同时使用")
    if level not in (None, "off") and (t is not None or p is not None) and api in (
        "anthropic-messages", "openai-responses", "azure-openai-responses", "openai-completions",
        "openai-codex-responses",
    ):
        raise ValueError("该协议启用推理时不能同时指定采样参数")

    gemini = api in ("google-generative-ai", "google-vertex")
    bedrock = api == "bedrock-converse-stream"
    pi = api == "pi-messages"
    fields: dict = {}
    if t is not None:
        fields["temperature"] = t
    if p is not None:
        fields["topP" if gemini or bedrock else "top_p"] = p
    if limit:
        key = {"openai-completions": "max_completion_tokens", "anthropic-messages": "max_tokens",
               "mistral-conversations": "max_tokens", "bedrock-converse-stream": "maxTokens",
               "pi-messages": "maxTokens"}.get(api, "maxOutputTokens" if gemini else "max_output_tokens")
        fields[key] = limit
    if level:
        off = level == "off"
        gemini_level = gemini and bool(re.search(r"gemini-(?:[3-9]|\d{2,})", spec.model_id.lower()))
        if budget and not (api == "anthropic-messages" or (gemini and not gemini_level)):
            raise ValueError("该模型仅支持推理等级，不支持指定 thinking_budget")
        if api == "openai-completions":
            fields["reasoning_effort"] = "none" if off else level
        elif api.endswith("-responses"):
            fields["reasoning"] = {"effort": "none"} if off else {"effort": level, "summary": "auto"}
        elif api == "anthropic-messages":
            if off:
                fields["thinking"] = {"type": "disabled"}
            elif spec.thinking_mode == "adaptive":
                if budget:
                    raise ValueError("自适应推理不能指定 thinking_budget")
                fields.update(thinking={"type": "adaptive"}, output_config={"effort": level})
            else:
                amount = budget or BUDGETS[level]
                maximum = limit or min(spec.max_output_tokens or 4096, 4096)
                if not 1024 <= amount < maximum:
                    raise ValueError("推理预算需至少 1024 且小于输出上限，请调整 max_output_tokens")
                fields["thinking"] = {"type": "enabled", "budget_tokens": amount}
        elif gemini:
            if gemini_level:
                if off:
                    raise ValueError("此 Gemini 模型无法通过 thinkingLevel 关闭推理")
                fields["thinkingConfig"] = {"thinkingLevel": level.upper()}
            else:
                fields["thinkingConfig"] = {"thinkingBudget": 0 if off else budget or BUDGETS[level]}
        elif api == "google-interactions":
            fields["thinking_level"] = "none" if off else level
        elif pi:
            fields["reasoning"] = level
        else:
            raise ValueError(f"协议 {api} 暂不支持推理等级")
    if gemini:
        return {"generationConfig": fields}
    if bedrock:
        return {"inferenceConfig": fields}
    if api == "google-interactions":
        return {"generation_config": fields}
    if pi:
        return {"options": fields}
    return fields
