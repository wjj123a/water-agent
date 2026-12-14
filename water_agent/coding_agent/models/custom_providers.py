"""用户自定义 OpenAI 兼容服务。每条连接单独绑定地址、协议、模型和密钥。"""

import base64
import json
import os
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from filelock import FileLock

from water_agent.ai.models import CHAT_API, ModelSpec

APIS = (CHAT_API, "openai-responses")
WINDOWS = sys.platform == "win32"


def custom_id(value: str) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"custom-[a-f0-9]{32}", value))


def endpoint(raw: object) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("请填写 Base URL")
    value = raw.strip().rstrip("/")
    try:
        parts = urlsplit(value)
        url = httpx.URL(value)
        local = url.host in ("localhost", "127.0.0.1", "::1")
        if (not parts.hostname or not url.host or parts.port == 0 or parts.username is not None
                or not (url.scheme == "https" or (local and url.scheme == "http"))
                or any(char in value for char in ("?", "#", "\\", "@"))
                or any(not c.isprintable() or c.isspace() for c in value)
                or url.path.lower().endswith(("/chat/completions", "/responses", "/models"))):
            raise ValueError
    except (ValueError, httpx.InvalidURL):
        raise ValueError("请填写 HTTPS 或本机 HTTP 服务根地址，不含凭据、查询参数或具体接口路径") from None
    return str(url).rstrip("/")


def _valid_model(name: object) -> bool:
    return (isinstance(name, str) and bool(re.fullmatch(r"[\w./:+-]{1,200}", name))
            and "::" not in name and "://" not in name and not name.lower().startswith(("sk-", "sk_")))


def _models(value: object) -> list[str]:
    if not isinstance(value, list) or not value or len(value) > 1000:
        raise ValueError("请提供 1 至 1000 个模型 ID")
    if not all(_valid_model(name) for name in value):
        raise ValueError("模型 ID 无效，请勿填入密钥、地址或空格")
    return list(dict.fromkeys(value))


def _public(provider: str, data: dict) -> dict:
    name = data.get("name")
    if (not isinstance(name, str) or not name.strip() or not name.isprintable()
            or len(name) > 64 or name.lower().startswith(("sk-", "sk_"))):
        raise ValueError("请填写不超过 64 个字符的提供商名称")
    if data.get("api") not in APIS:
        raise ValueError("请选择 Chat Completions 或 Responses")
    return {"id": provider, "name": name.strip(), "api": data["api"], "baseUrl": endpoint(data.get("baseUrl")),
            "models": _models(data.get("models")), "hasKey": True}


def _protect(key: str, binding: bytes) -> dict:
    if WINDOWS:
        import win32crypt  # type: ignore[import-untyped]

        try:
            cipher = win32crypt.CryptProtectData(key.encode(), None, binding, None, None, 1)
        except Exception:
            raise RuntimeError("Windows 无法保护密钥，配置未更改") from None
        return {"format": "dpapi", "value": base64.b64encode(cipher).decode("ascii")}
    return {"format": "plain", "value": key}


def _reveal(row: dict) -> str:
    try:
        secret = row["secret"]
        if WINDOWS and secret["format"] == "dpapi":
            import win32crypt  # type: ignore[import-untyped]

            binding = (row["id"] + "\n" + row["baseUrl"]).encode()
            cipher = base64.b64decode(secret["value"], validate=True)
            return win32crypt.CryptUnprotectData(cipher, binding, None, None, 1)[1].decode()
        if not WINDOWS and secret["format"] == "plain":
            return secret["value"]
    except Exception:
        pass
    raise ValueError("无法读取此提供商密钥，请重新填写 API Key")


class CustomProviders:
    def __init__(self, path: Path | None):
        self.path = path

    def _read(self) -> dict[str, dict]:
        if self.path is None:
            return {}
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(rows, dict) or not all(custom_id(k) and isinstance(v, dict) for k, v in rows.items()):
                raise ValueError
            return {key: {**_public(key, row), "secret": row["secret"]} for key, row in rows.items()}
        except FileNotFoundError:
            return {}
        except (KeyError, ValueError, TypeError):
            raise ValueError("自定义提供商配置损坏，请检查用户目录中的 providers.json") from None

    def _lock(self) -> FileLock:
        if self.path is None:
            raise ValueError("没有可用的用户配置目录")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        return FileLock(str(self.path) + ".lock", timeout=3, mode=0o600)

    def _write(self, rows: dict) -> None:
        assert self.path is not None
        tmp = NamedTemporaryFile(dir=self.path.parent, mode="w", encoding="utf-8", delete=False)
        try:
            with tmp:
                json.dump(rows, tmp, indent=2, ensure_ascii=False)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, self.path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def _row(self, provider: str) -> dict:
        if not custom_id(provider) or not (row := self._read().get(provider)):
            raise ValueError("提供商已移除，请重新选择模型")
        return row

    def connection(self, provider: str) -> tuple[dict, str]:
        row = self._row(provider)
        return _public(provider, row), _reveal(row)

    def describe(self, provider: str, model: str) -> ModelSpec:
        row = self._row(provider)
        if model not in row["models"]:
            raise ValueError("模型不在该提供商目录中")
        return ModelSpec(provider, model, row["api"])

    @staticmethod
    def _key(data: dict, url: str, old: dict | None) -> str:
        key = data.get("apiKey", "")
        if not isinstance(key, str):
            raise ValueError("API Key 无效")
        if not key and old:
            if old["baseUrl"] != url:
                raise ValueError("Base URL 已改变，请为新地址重新填写 API Key")
            return _reveal(old)
        if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
            raise ValueError("请填写 API Key，不含空白和控制字符")
        if len(key) >= 8 and key in url:
            raise ValueError("请勿在服务地址中填写密钥")
        return key

    def save(self, data: dict, active: set[str]) -> dict:
        provider = data.get("id") or "custom-" + uuid4().hex
        with self._lock():
            rows = self._read()
            if not custom_id(provider) or (data.get("id") and provider not in rows):
                raise ValueError("提供商不存在，请刷新后重试")
            old = rows.get(provider)
            info = _public(provider, data)
            key = self._key(data, info["baseUrl"], old)
            if key == info["name"] or key in info["models"] or (
                len(key) >= 8 and any(key in text for text in [info["name"], *info["models"]])
            ):
                raise ValueError("请勿把 API Key 填入名称或模型列表")
            if any(p != provider and r["name"].casefold() == info["name"].casefold() for p, r in rows.items()):
                raise ValueError("该名称已被其他提供商使用")
            for alias in active:
                if old and alias.startswith(provider + "::") and (
                    old["baseUrl"] != info["baseUrl"] or old["api"] != info["api"]
                    or alias.partition("::")[2] not in info["models"]
                ):
                    raise ValueError("该连接正在使用，请先切换相关工作区的模型，再修改地址、协议或移除正在使用的模型")
            binding = (provider + "\n" + info["baseUrl"]).encode()
            rows[provider] = {**info, "secret": _protect(key, binding)}
            self._write(rows)
            return info

    def delete(self, provider: str, active: set[str]) -> None:
        with self._lock():
            rows = self._read()
            if not custom_id(provider) or provider not in rows:
                raise ValueError("提供商不存在")
            if any(name.startswith(provider + "::") for name in active):
                raise ValueError("该提供商正在使用，请先切换相关工作区的模型")
            del rows[provider]
            self._write(rows)

    async def discover(self, data: dict) -> list[str]:
        url = endpoint(data.get("baseUrl"))
        key = self._key(data, url, self._row(data["id"]) if data.get("id") else None)
        try:
            async with httpx.AsyncClient(timeout=10, follow_redirects=False, trust_env=False) as client:
                result = await client.get(url + "/models", headers={"Authorization": "Bearer " + key})
            if result.status_code != 200:
                raise RuntimeError(f"读取模型失败（HTTP {result.status_code}），也可手动填写模型 ID")
            rows = result.json().get("data")
            if not isinstance(rows, list):
                raise ValueError
            ids = [item["id"] for item in rows if isinstance(item, dict) and _valid_model(item.get("id"))
                   and key != item["id"] and (len(key) < 8 or key not in item["id"])]
            return _models(ids)
        except (httpx.HTTPError, OSError, AttributeError, ValueError):
            raise RuntimeError("无法读取标准模型列表，请核对地址和密钥，或手动填写模型 ID") from None

    def list(self) -> list[dict]:
        return [{k: v for k, v in row.items() if k != "secret"} for row in self._read().values()]
