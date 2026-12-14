"""按提供方保存凭据。auth.json 包含明文秘密，只用于用户级存储。"""

import asyncio
import json
import math
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from filelock import FileLock, Timeout

from water_agent.ai.auth.credentials import Credential, parse_credential

Update = Callable[[Credential | None], Awaitable[Credential | None]]


@dataclass(frozen=True, slots=True)
class CredentialInfo:
    provider_id: str
    type: Literal["api_key", "oauth"]


def _check_provider(provider: str) -> None:
    if not isinstance(provider, str) or not provider or provider != provider.strip() or not provider.isprintable():
        raise ValueError("提供方名称不能为空，不能含控制字符或首尾空格")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("凭据文件中存在重复字段")
    return data


class AuthStorage:
    def __init__(self, path: str | Path | None = None, *, lock_timeout: float = 60.0):
        if not math.isfinite(lock_timeout) or lock_timeout < 0:
            raise ValueError("lock_timeout 必须为有限的非负秒数")
        target = Path.home() / ".water_agent" / "auth.json" if path is None else Path(path)
        self.path = target.expanduser().resolve()
        self.lock_timeout = lock_timeout

    @asynccontextmanager
    async def _locked(self) -> AsyncIterator[None]:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # 替换 auth.json 会改变文件本身，锁必须放在独立路径。每个任务持有独立的锁实例。
        lock = FileLock(str(self.path) + ".lock", mode=0o600)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.lock_timeout
        while True:
            try:
                lock.acquire(blocking=False)
                break
            except Timeout:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError("等待凭据文件锁超时") from None
                # 持锁的协程可能正在等待刷新令牌，不能阻塞事件循环。
                await asyncio.sleep(min(0.05, remaining))
        try:
            yield
        finally:
            lock.release()

    def _load(self) -> dict[str, Credential]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_fields)
            if not isinstance(data, dict):
                raise ValueError
            records: dict[str, Credential] = {}
            for provider, raw in data.items():
                _check_provider(provider)
                records[provider] = parse_credential(raw)
            return records
        except FileNotFoundError:
            return {}
        except (ValueError, RecursionError):
            raise ValueError("凭据文件格式无效，请检查 auth.json") from None

    def _save(self, records: dict[str, Credential]) -> None:
        data = {name: credential.to_dict() for name, credential in records.items()}
        temporary = NamedTemporaryFile(mode="w", dir=self.path.parent, encoding="utf-8",
                                      prefix=f".{self.path.name}.", suffix=".tmp", delete=False)
        try:
            with temporary:
                json.dump(data, temporary, ensure_ascii=False, indent=2, allow_nan=False)
                temporary.flush()
                os.fsync(temporary.fileno())
            # Windows 上替换前必须关闭临时文件。
            os.replace(temporary.name, self.path)
        except BaseException:
            Path(temporary.name).unlink(missing_ok=True)
            raise

    def read_sync(self, provider: str) -> Credential | None:
        _check_provider(provider)
        return self._load().get(provider)

    async def read(self, provider: str) -> Credential | None:
        return await asyncio.to_thread(self.read_sync, provider)

    async def list(self) -> list[CredentialInfo]:
        records = await asyncio.to_thread(self._load)
        return [CredentialInfo(name, credential.type) for name, credential in records.items()]

    async def modify(self, provider: str, update: Update) -> Credential | None:
        """在锁内用最新凭据调用 update。返回 None 表示跳过写入，删除请用 delete。"""
        _check_provider(provider)
        async with self._locked():
            records = self._load()
            current = records.get(provider)
            updated = await update(deepcopy(current))
            if updated is None:
                return current
            if not isinstance(updated, Credential):
                raise TypeError("凭据更新函数必须返回 Credential 或 None")
            # env 和 extra 可以嵌套可变数据，落盘前重新验证。
            records[provider] = parse_credential(updated.to_dict())
            self._save(records)
            return records[provider]

    async def delete(self, provider: str) -> None:
        _check_provider(provider)
        async with self._locked():
            records = self._load()
            if provider in records:
                del records[provider]
                self._save(records)
