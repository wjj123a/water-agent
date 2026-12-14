"""桌面模型目录和选择偏好。目录中只包含公开描述，认证仍由会话处理。"""

import hashlib
import json
import os
import re
from pathlib import Path

import httpx

from water_agent.ai.auth import ApiKeyCredential
from water_agent.ai.auth.environment import KEY_ENV
from water_agent.ai.client import AGNES_CHAT_MODELS, AGNES_CN_BASE_URL
from water_agent.coding_agent.config.live_settings import LiveSettings
from water_agent.coding_agent.config.storage import save_json
from water_agent.coding_agent.models import CredentialResolver
from water_agent.coding_agent.models.clients import known_provider
from water_agent.coding_agent.models.custom_providers import WINDOWS

_CHAT = re.compile(r"agnes-\d+(?:\.\d+)*-(?:flash|pro)(?:-[a-z0-9]+)*")
_IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._/+:-]{0,199}")


def chat_ids(payload: dict) -> list[str]:
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("无法识别国内站返回的模型列表")
    ids = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("id")
        endpoints = row.get("supported_endpoint_types", ["openai"])
        if (isinstance(name, str) and len(name) <= 120 and _CHAT.fullmatch(name)
                and isinstance(endpoints, list) and "openai" in endpoints and name not in ids):
            ids.append(name)
    if not ids:
        raise ValueError("模型列表中没有可识别的对话模型，已保留已有目录")
    return ids


async def refresh_agnes(credentials: CredentialResolver) -> list[str]:
    credential = await credentials.resolve("agnes")
    if not isinstance(credential, ApiKeyCredential) or not credential.key:
        raise ValueError("请先配置 AGNES_API_KEY")
    try:
        async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
            response = await client.get(AGNES_CN_BASE_URL + "/models",
                                        headers={"Authorization": "Bearer " + credential.key})
    except (httpx.HTTPError, OSError):
        raise RuntimeError("连接 Agnes 国内站失败，已保留已有目录") from None
    if response.status_code != 200:
        raise RuntimeError(f"读取模型列表失败（HTTP {response.status_code}），已保留已有目录")
    try:
        data = response.json()
    except ValueError:
        raise ValueError("模型目录响应格式错误") from None
    return chat_ids(data)


def _fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:24]


class ModelChoices:
    """按启动端点和显式目录隔离偏好，工作区默认值优先于同一配置下的全局值。"""

    def __init__(self, live: LiveSettings):
        self.live = live
        directory = getattr(live, "user_dir", None)
        self.path = Path(directory) / "model-preferences.json" if directory else None
        self.workspace = _fingerprint(os.path.normcase(str(live.session.cwd)))
        self.memory: dict = {}

    @property
    def options(self) -> dict:
        return getattr(self.live.resources, "options", {})

    @property
    def dynamic(self) -> bool:
        return self.options.get("models") is None

    @property
    def agnes(self) -> bool:
        return (self.options.get("base_url") or "").rstrip("/") == AGNES_CN_BASE_URL

    def _load(self) -> tuple[dict, dict]:
        endpoint = self.options.get("base_url") or os.getenv("OPENAI_BASE_URL") or "openai"
        catalog = sorted((k, v.provider, v.model_id, v.api) for k, v in (self.options.get("models") or {}).items())
        profile = _fingerprint(json.dumps([endpoint.rstrip("/"), self.dynamic, catalog]))
        data = self.memory
        if self.path and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or not isinstance(data.get(profile, {}), dict):
                    raise ValueError
            except ValueError:
                raise ValueError("model-preferences.json 格式错误，请检查模型偏好文件") from None
        return data, data.setdefault(profile, {})

    def _save(self, data: dict) -> None:
        if self.path:
            save_json(self.path, data)
        else:
            self.memory = data

    def picker(self) -> dict:
        _, prefs = self._load()
        session = self.live.session
        models = {row["name"]: row for row in session.get_available_models()}
        custom = session.credentials.custom.list() if self.dynamic and session.credentials else []
        for service in custom:
            for identity in service["models"]:
                alias = service["id"] + "::" + identity
                models[alias] = {"model_id": identity, "provider": service["id"], "api": service["api"]}
        manual = prefs.get("manual", []) if self.dynamic else []
        remote = prefs.get("agnes", []) if self.agnes and self.dynamic else []
        if remote:
            for name in AGNES_CHAT_MODELS:
                if name not in remote and name != session.model_name:
                    models.pop(name, None)
        for name in [*manual, *("agnes::" + key for key in remote if key not in AGNES_CHAT_MODELS)]:
            if name not in models and isinstance(name, str) and "::" in name:
                spec = session.describe_model(name)
                models[name] = vars(spec)
        items = []
        needs_images = session.requires_images
        for name, spec_data in models.items():
            modalities = spec_data.get("input_types", ("text",))
            items.append({
                "name": name, "id": spec_data.get("model_id", name),
                "provider": spec_data.get("provider", "local"), "api": spec_data.get("api", ""),
                "vision": "image" in modalities, "levels": list(spec_data.get("thinking_levels", ())),
                "window": spec_data.get("context_window"), "maxOutput": spec_data.get("max_output_tokens"),
                "manual": name in manual, "blocked": needs_images and "image" not in modalities,
            })
        defaults = prefs.get("defaults", {})
        return {
            "items": items, "canAdd": self.dynamic, "canRefresh": self.dynamic and self.agnes,
            "custom": custom, "protectedKeys": WINDOWS,
            "providers": [{"id": key, "env": env} for key, env in KEY_ENV.items() if known_provider(key)],
            "favorites": [n for n in prefs.get("favorites", []) if n in models],
            "recent": [n for n in prefs.get("recent", []) if n in models],
            "global": defaults.get("global"), "workspace": defaults.get(self.workspace),
        }

    def _require(self, name: str) -> dict:
        row = next((r for r in self.picker()["items"] if r["name"] == name), None)
        if row is None:
            raise ValueError("该模型不在可选目录中，请重新选择")
        return row

    def check_provider_defaults(self, provider: str, models: list[str]) -> None:
        data, _ = self._load()
        for profile in data.values():
            for choice in profile.get("defaults", {}).values():
                owner, _, model = choice["name"].partition("::")
                if owner == provider and model not in models:
                    raise ValueError("该模型仍是新会话默认值，请先更换默认模型")

    async def switch(self, name: str) -> str:
        self._require(name)
        await self.live.session.switch_model(name)
        try:
            data, prefs = self._load()
            prefs["recent"] = [name, *(m for m in prefs.get("recent", []) if m != name)][:8]
            self._save(data)
        except OSError:
            return f"已切换到 {name}，未能保存最近使用记录"
        return f"已切换到 {name.partition('::')[2] or name}"

    async def new(self, *, startup: bool = False) -> str:
        session = self.live.session
        if startup and (session.session_file or getattr(self.live.resources, "explicit_model", False)
                        or any(m["role"] != "system" for m in session.messages)):
            return ""
        picker = self.picker()
        choice = picker["workspace"] or picker["global"]
        if choice:
            try:
                self._require(choice["name"])
                await session.new_with_model(choice["name"], choice.get("thinking"))
            except (RuntimeError, ValueError, OSError) as error:
                if not startup:
                    raise
                return f"默认模型不可用，已保留启动模型。{error}"
        elif not startup:
            session.reset()
        return ""

    async def update(self, cmd: dict) -> str:
        kind, name = cmd["type"], cmd.get("name")
        session = self.live.session
        if kind == "models_refresh":
            if not self.dynamic or not self.agnes or session.credentials is None:
                raise ValueError("当前目录不支持从 Agnes 刷新")
            found = await refresh_agnes(session.credentials)
            data, prefs = self._load()
            prefs["agnes"] = found
            self._save(data)
            return f"已从 Agnes 国内站读取 {len(found)} 个对话模型"
        if kind == "model_add":
            provider, identity = cmd.get("provider"), cmd.get("id")
            if not self.dynamic or not isinstance(provider, str) or provider not in KEY_ENV or not known_provider(provider):
                raise ValueError("请选择允许的提供方")
            if (not isinstance(identity, str) or not _IDENTIFIER.fullmatch(identity) or "::" in identity
                    or identity.lower().startswith(("sk-", "sk_", "api-key", "bearer"))
                    or (provider == "agnes" and identity.startswith(("agnes-image-", "agnes-video-")))):
                raise ValueError("请输入对话模型 ID，请勿输入密钥或地址")
            if any(m["provider"] == provider and m["id"] == identity for m in self.picker()["items"]):
                raise ValueError("该模型已在目录中")
            alias = f"{provider}::{identity}"
            session.describe_model(alias)
            data, prefs = self._load()
            prefs.setdefault("manual", []).append(alias)
            self._save(data)
            return f"已添加 {alias}，切换时将检查凭据"
        if kind == "model_default":
            scope = cmd.get("scope")
            if scope not in ("global", "workspace") or "name" not in cmd:
                raise ValueError("请选择默认值的生效范围")
            level = cmd.get("thinking")
            if name is not None:
                item = self._require(name)
                if level is not None and level not in item["levels"]:
                    raise ValueError("不支持该推理等级")
                await session.prepare_new_model(name, level)
            data, prefs = self._load()
            defaults = prefs.setdefault("defaults", {})
            key = "global" if scope == "global" else self.workspace
            if name is None:
                defaults.pop(key, None)
            else:
                defaults[key] = {"name": name, "thinking": level}
            self._save(data)
            return "已更新新会话默认值，当前会话保持不变"
        if not isinstance(name, str):
            raise ValueError("请指定模型名称")
        item = self._require(name)
        data, prefs = self._load()
        if kind == "model_favorite":
            favorites = prefs.setdefault("favorites", [])
            if name in favorites:
                favorites.remove(name)
            else:
                favorites.append(name)
        elif kind == "model_remove":
            if not item["manual"] or name == session.model_name:
                raise ValueError("仅能移除手动添加且未使用的模型")
            if any(choice["name"] == name for choice in prefs.get("defaults", {}).values()):
                raise ValueError("请先取消该模型的新会话默认值")
            for key in ("manual", "favorites", "recent"):
                prefs[key] = [m for m in prefs.get(key, []) if m != name]
        else:
            raise ValueError("未知模型设置")
        self._save(data)
        return ""
