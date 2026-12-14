"""提供方凭据的内存表示。to_dict 包含敏感值，仅用于显式导出。"""

import json
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Literal


def _check_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"{name} 必须为非空字符串且不能包含控制字符")


def _check_ms(value: object, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} 必须为非负整数毫秒数")


@dataclass(frozen=True, slots=True)
class ApiKeyCredential:
    """密钥和提供方专属配置。支持仅指定 AWS_PROFILE 等配置的凭据。"""

    key: str | None = field(default=None, repr=False)
    env: dict[str, str] | None = field(default=None, repr=False)
    type: Literal["api_key"] = field(default="api_key", init=False)

    def __post_init__(self) -> None:
        if self.key is not None:
            _check_text(self.key, "key")
        if self.env is not None:
            if not isinstance(self.env, dict):
                raise ValueError("env 必须为字符串字典")
            for name, value in self.env.items():
                _check_text(name, "env 配置名")
                _check_text(value, "env 配置值")
            object.__setattr__(self, "env", self.env.copy())
        if self.key is None and not self.env:
            raise ValueError("api_key 凭据至少需要 key 或非空 env")

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {"type": self.type}
        if self.key is not None:
            data["key"] = self.key
        if self.env is not None:
            data["env"] = self.env.copy()
        return data


_OAUTH_FIELDS = {"type", "access", "refresh", "expires"}


@dataclass(frozen=True, slots=True)
class OAuthCredential:
    """expires 是 Unix 毫秒时间戳。不能刷新的令牌显式使用空 refresh。"""

    access: str = field(repr=False)
    refresh: str = field(repr=False)
    expires: int
    extra: dict[str, object] = field(default_factory=dict, repr=False)
    type: Literal["oauth"] = field(default="oauth", init=False)

    def __post_init__(self) -> None:
        _check_text(self.access, "access")
        if self.refresh != "":
            _check_text(self.refresh, "refresh")
        _check_ms(self.expires, "expires")
        if not isinstance(self.extra, dict) or _OAUTH_FIELDS.intersection(self.extra):
            raise ValueError("OAuth 扩展字段必须为字典且不能覆盖标准字段")
        # JSON 往返同时复制嵌套配置，拒绝会被转换成其他类型的字段。
        try:
            copied = json.loads(json.dumps(self.extra, allow_nan=False))
        except (TypeError, ValueError, RecursionError):
            raise ValueError("OAuth 扩展字段必须是有效的 JSON 数据") from None
        if copied != self.extra:
            raise ValueError("OAuth 扩展字段必须支持无损 JSON 往返")
        object.__setattr__(self, "extra", copied)

    def is_expired(self, *, now_ms: int | None = None, min_validity_ms: int = 0) -> bool:
        """剩余有效期小于或等于指定窗口时返回 True。"""
        if now_ms is None:
            now_ms = time.time_ns() // 1_000_000
        _check_ms(now_ms, "now_ms")
        _check_ms(min_validity_ms, "min_validity_ms")
        return now_ms + min_validity_ms >= self.expires

    def to_dict(self) -> dict[str, object]:
        return {**deepcopy(self.extra), "type": self.type, "access": self.access,
                "refresh": self.refresh, "expires": self.expires}


Credential = ApiKeyCredential | OAuthCredential


def parse_credential(data: object) -> Credential:
    """按 type 解析单个提供方的凭据，不在异常中回显输入。"""
    if not isinstance(data, dict):
        raise ValueError("凭据必须为字典")
    if data.get("type") == "api_key":
        if data.keys() - {"type", "key", "env"}:
            raise ValueError("api_key 凭据包含未知字段")
        return ApiKeyCredential(key=data.get("key"), env=data.get("env"))
    if data.get("type") == "oauth":
        if not _OAUTH_FIELDS.issubset(data):
            raise ValueError("oauth 凭据需要 access、refresh 和 expires")
        extra = {k: v for k, v in data.items() if k not in _OAUTH_FIELDS}
        return OAuthCredential(data["access"], data["refresh"], data["expires"], extra)
    raise ValueError("凭据 type 必须为 api_key 或 oauth")
