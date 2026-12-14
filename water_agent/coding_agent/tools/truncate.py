from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

DEFAULT_MAX_BYTES = 50 * 1024


@dataclass(frozen=True)
class HeadResult:
    text: str
    count: int
    reason: Literal["limit", "bytes"] | None


def validate_positive_int(name: str, value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def truncate_head(
    items: Iterable[str],
    *,
    limit: int,
    max_bytes: int = DEFAULT_MAX_BYTES,
    separator: str = "\n",
) -> HeadResult:
    """保留能完整放入正文的前几项，遇到第一个被省略的条目即停止。"""
    validate_positive_int("limit", limit)
    validate_positive_int("max_bytes", max_bytes)
    parts: list[str] = []
    reason: Literal["limit", "bytes"] | None = None
    remaining = max_bytes
    separator_size = len(separator.encode("utf-8"))

    for item in items:
        # 确认还有下一项才报告数量截断，恰好读完时不提示。
        if len(parts) == limit:
            reason = "limit"
            break

        if parts:
            remaining -= separator_size
        # UTF-8 每个字符至少占一个字节，避免为超长行编码整段文本。
        if len(item) > remaining:
            reason = "bytes"
            break
        remaining -= len(item.encode("utf-8"))
        if remaining < 0:
            reason = "bytes"
            break
        parts.append(item)

    return HeadResult(separator.join(parts), len(parts), reason)


def format_listing(result: HeadResult, *, unit: str, empty: str) -> str:
    """为采用默认字节上限的目录和搜索工具添加提示。"""
    if result.reason == "limit":
        notice = f"[{result.count} {unit} limit reached. Use limit={result.count * 2} for more]"
    elif result.reason == "bytes":
        notice = f"[{DEFAULT_MAX_BYTES // 1024} KiB limit reached]"
    else:
        return result.text if result.count else empty
    return f"{result.text}\n\n{notice}" if result.count else notice
