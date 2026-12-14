"""按提供方解析凭据。已保存的凭据失效时禁止切换到环境中的其他账号。"""

import os
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

from ..custom import CustomProviders, custom_id
from .credentials import ApiKeyCredential, Credential, OAuthCredential
from .oauth import CodexOAuth, Notify, OAuthProvider
from .storage import AuthStorage

KEY_ENV = {
    "agnes": "AGNES_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
    "mistral": "MISTRAL_API_KEY", "google": "GEMINI_API_KEY", "azure": "AZURE_OPENAI_API_KEY",
    "azure-openai": "AZURE_OPENAI_API_KEY", "pi": "PI_MESSAGES_API_KEY", "radius": "RADIUS_API_KEY",
    "google-ai-ultra": "GOOGLE_AI_ULTRA_ACCESS_TOKEN", "google-vertex": "GOOGLE_CLOUD_API_KEY",
    "openai-codex": "OPENAI_CODEX_ACCESS_TOKEN",
}
AWS = {"amazon-bedrock", "bedrock"}


class CredentialError(RuntimeError):
    pass


def environment_credential(provider: str) -> ApiKeyCredential | None:
    if provider in AWS:
        return None
    variable = KEY_ENV[provider]
    key = os.getenv(variable, "").strip()
    if key:
        return ApiKeyCredential(key)
    if provider == "google-vertex":
        return None
    raise CredentialError(f"缺少 {variable}，请配置环境变量或使用 /login {provider}")


class CredentialResolver:
    def __init__(self, storage: AuthStorage | None = None, *, temporary: Mapping[str, Credential] | None = None,
                 oauth: Mapping[str, OAuthProvider] | None = None):
        if storage is None:
            # 无主目录的服务进程仍可显式注入凭据或使用环境变量，绝不在项目里建 auth.json。
            try:
                home = Path.home()
            except RuntimeError:
                home = None
            if home is not None:
                storage = AuthStorage(home / ".water_agent" / "auth.json")
        self._storage = storage
        self.custom = CustomProviders(storage.path.with_name("providers.json") if storage else None)
        self.temporary = dict(temporary or {})
        self.oauth: dict[str, OAuthProvider] = {"openai-codex": CodexOAuth(), **(oauth or {})}

    @property
    def storage(self) -> AuthStorage:
        if self._storage is None:
            raise CredentialError("没有用户主目录，请指定凭据存储路径")
        return self._storage

    def snapshot(self, provider: str, *, custom_openai_url: bool = False) -> Credential | None:
        """供同步选模校验使用。OAuth 刷新只在异步入口执行。"""
        if custom_id(provider):
            info, key = self.custom.connection(provider)
            return ApiKeyCredential(key, {"url": info["baseUrl"], "api": info["api"],
                                          "models": " ".join(info["models"])})
        value = self.temporary.get(provider)
        if value is None and self._storage is not None:
            value = self._storage.read_sync(provider)
            if value is not None and provider == "openai" and custom_openai_url:
                raise CredentialError("自定义 base_url 不能使用已保存的 OpenAI 密钥，请显式提供临时凭据")
        if value is None:
            if provider not in KEY_ENV and provider not in AWS:
                raise CredentialError("未知的凭据提供方")
            return environment_credential(provider)
        if isinstance(value, OAuthCredential):
            if provider not in self.oauth:
                raise CredentialError(f"不支持此 OAuth 凭据，请重新 /login {provider}")
        elif provider in AWS:
            if value.key or not (value.env or {}).get("AWS_PROFILE"):
                raise CredentialError("Bedrock 本地凭据需要 AWS_PROFILE")
        elif not value.key:
            raise CredentialError(f"本地凭据缺少密钥，请重新 /login {provider}")
        return value

    async def resolve(self, provider: str, *, custom_openai_url: bool = False) -> Credential | None:
        value = self.snapshot(provider, custom_openai_url=custom_openai_url)
        if not isinstance(value, OAuthCredential) or not value.is_expired(min_validity_ms=300_000):
            return value
        if provider in self.temporary:
            if value.is_expired():
                raise CredentialError("临时令牌已过期，请更新调用方提供的凭据")
            return value

        async def refresh(current: Credential | None) -> Credential | None:
            # 别的进程可能刚完成刷新、退出或改用密钥。
            if not isinstance(current, OAuthCredential) or not current.is_expired(min_validity_ms=300_000):
                return None
            if not current.refresh and not current.is_expired():
                return None
            if current.refresh:
                try:
                    updated = await self.oauth[provider].refresh(current)
                    if isinstance(updated, OAuthCredential) and not updated.is_expired():
                        return updated
                except Exception:
                    pass
            raise CredentialError(f"刷新失败或授权已过期，请重新 /login {provider}")

        result = await self.storage.modify(provider, refresh)
        if not isinstance(result, OAuthCredential):
            raise CredentialError("登录状态已经改变，请重新选择模型")
        return result

    async def login(self, provider: str, *, read_secret: Callable[[str], Awaitable[str]], notify: Notify) -> None:
        storage = self.storage
        value: Credential
        if provider in self.oauth:
            try:
                value = await self.oauth[provider].login(notify)
                if not isinstance(value, OAuthCredential) or value.is_expired():
                    raise ValueError
            except TimeoutError:
                raise CredentialError("设备登录超时，请重试") from None
            except Exception:
                raise CredentialError("授权失败，原凭据未更改") from None
        elif provider in KEY_ENV or provider in AWS:
            label = "AWS_PROFILE" if provider in AWS else KEY_ENV[provider]
            key = (await read_secret(f"输入 {label}（隐藏输入，回车取消）> ")).strip()
            if not key or key == "/cancel":
                raise CredentialError("已取消登录")
            value = ApiKeyCredential(env={"AWS_PROFILE": key}) if provider in AWS else ApiKeyCredential(key)
        else:
            raise CredentialError("未知的凭据提供方")

        async def replace(_: Credential | None) -> Credential:
            return value

        await storage.modify(provider, replace)

    async def logout(self, provider: str) -> None:
        if provider not in KEY_ENV and provider not in AWS and provider not in self.oauth:
            raise CredentialError("未知的凭据提供方")
        await self.storage.delete(provider)
