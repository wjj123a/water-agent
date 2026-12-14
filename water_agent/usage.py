"""会话级请求统计。输入含缓存，输出含推理，在计价时只计算一次。"""

import math
from dataclasses import asdict, dataclass, fields


def _amount(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < math.inf


@dataclass(frozen=True)
class TokenPrices:
    """美元 / 百万 token。未登记的价格和明确的零价分开处理。"""

    input: float | None = None
    output: float | None = None
    cache_read: float | None = None
    cache_write: float | None = None

    def __post_init__(self) -> None:
        if any(rate is not None and not _amount(rate) for rate in asdict(self).values()):
            raise ValueError("模型单价必须为非负有限数字")


@dataclass
class UsageStats:
    requests: int = 0
    retries: int = 0
    summary_requests: int = 0
    missing_usage_requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    summary_tokens: int = 0
    retry_tokens: int = 0
    estimated_usd: float = 0
    reported_usd: float = 0
    estimated_requests: int = 0
    reported_requests: int = 0
    unknown_cost_requests: int = 0

    @classmethod
    def restore(cls, data: dict) -> "UsageStats":
        if not isinstance(data, dict):
            raise ValueError("用量快照必须为对象")
        for item in fields(cls):
            value = data.get(item.name, 0)
            if not _amount(value) or (not item.name.endswith("_usd") and type(value) is not int):
                raise ValueError("无效的会话用量快照")
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})

    def record(self, usage: dict | None, prices: TokenPrices | None = None, *,
               summary: bool = False, retry: bool = False) -> None:
        self.requests += 1
        self.summary_requests += int(summary)
        self.retries += int(retry)
        data = usage if isinstance(usage, dict) else {}
        tokens = {k: v for k, v in data.items() if type(v) is int and v >= 0}
        inputs, outputs = tokens.get("input_tokens", 0), tokens.get("output_tokens", 0)
        read, write = tokens.get("cache_read_tokens", 0), tokens.get("cache_write_tokens", 0)
        total = tokens.get("total_tokens", inputs + outputs)
        if not any(name in tokens for name in ("input_tokens", "output_tokens", "total_tokens")):
            self.missing_usage_requests += 1
        self.input_tokens += inputs
        self.output_tokens += outputs
        self.total_tokens += total
        self.cache_read_tokens += read
        self.cache_write_tokens += write
        self.reasoning_tokens += tokens.get("reasoning_tokens", 0)
        self.summary_tokens += total if summary else 0
        self.retry_tokens += total if retry else 0
        if _amount(data.get("cost_usd")):
            self.reported_usd += data["cost_usd"]
            self.reported_requests += 1
            return
        if prices and "input_tokens" in tokens and "output_tokens" in tokens and inputs >= read + write:
            counts = (inputs - read - write, outputs, read, write)
            rates = (prices.input, prices.output, prices.cache_read, prices.cache_write)
            if all(not count or rate is not None for count, rate in zip(counts, rates)):
                self.estimated_usd += sum(n * (rate or 0) for n, rate in zip(counts, rates)) / 1_000_000
                self.estimated_requests += 1
                return
        self.unknown_cost_requests += 1

    def format(self) -> str:
        lines = [f"请求 {self.requests} 次，重试 {self.retries} 次，摘要请求 {self.summary_requests} 次",
                 f"输入 {self.input_tokens}（缓存读 {self.cache_read_tokens}，写 {self.cache_write_tokens}）",
                 f"输出 {self.output_tokens}（推理 {self.reasoning_tokens}），合计 {self.total_tokens} token",
                 f"其中摘要 {self.summary_tokens}，重试 {self.retry_tokens}，未返回用量 {self.missing_usage_requests} 次"]
        if self.reported_requests:
            lines.append(f"服务端报告费用 ${self.reported_usd:.8f}（{self.reported_requests} 次）")
        if self.estimated_requests:
            lines.append(f"按配置估算费用 ${self.estimated_usd:.8f}（{self.estimated_requests} 次）")
        if self.unknown_cost_requests:
            lines.append(f"费用未知 {self.unknown_cost_requests} 次")
        return "\n".join(lines)
