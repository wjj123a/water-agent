"""会话内的提供方连接。模型选择只保存名称，每次请求重新确认授权。"""

import os
from collections.abc import Callable
from contextlib import AsyncExitStack
from typing import Any

import httpx

from water_agent.ai.auth import ApiKeyCredential, Credential, CredentialError, OAuthCredential
from water_agent.ai.client import AGNES_CN_BASE_URL, create_openai_client
from water_agent.ai.models import CHAT_API, ModelSpec
from water_agent.ai.providers import ProtocolModel
from water_agent.ai.providers.openai_chat import OpenAIChatModel, build_model_error
from water_agent.ai.providers.transport import PROVIDERS, create_native_model, openai_transport
from water_agent.ai.registry import RegisteredModel
from water_agent.coding_agent.models import CredentialResolver
from water_agent.coding_agent.models.custom_providers import custom_id


def known_provider(name: str) -> bool:
    return custom_id(name) or name in ("openai", "agnes") or any(name in providers for providers in PROVIDERS.values())


class ProviderClients:
    def __init__(self, stack: AsyncExitStack, credentials: CredentialResolver, factory: Callable,
                 tools: list[dict], base_url: str | None):
        self.stack = stack
        self.credentials = credentials
        self.factory = factory
        self.tools = tools
        self.openai_url = None if base_url in (AGNES_CN_BASE_URL, AGNES_CN_BASE_URL + "/") else base_url
        self.openai_url = self.openai_url or os.getenv("OPENAI_BASE_URL")
        self.custom_openai_url = bool(self.openai_url and self.openai_url.rstrip("/") != "https://api.openai.com/v1")
        self.clients: dict[str, tuple[Credential, Any]] = {}
        self.http: dict[str, httpx.AsyncClient] = {}
        self.bedrock: dict[ModelSpec, tuple[Credential | None, ProtocolModel]] = {}

    def _adapter(self, spec: ModelSpec, credential: Credential | None) -> Callable:
        provider = spec.provider
        custom = custom_id(provider)
        if custom or provider in ("openai", "agnes"):
            if not isinstance(credential, ApiKeyCredential) or not credential.key:
                raise CredentialError(f"缺少 {provider} 的 API Key")
            config = credential.env or {}
            if custom and (config.get("api") != spec.api or spec.model_id not in config.get("models", "").split()):
                raise CredentialError("自定义连接配置已变化，请重新选择模型")
            if provider not in self.clients or self.clients[provider][0] != credential:
                if custom:
                    http = self.http.get(provider)
                    if http is None:
                        http = httpx.AsyncClient(timeout=120, follow_redirects=False, trust_env=False)
                        self.stack.push_async_callback(http.aclose)
                        self.http[provider] = http
                    client = self.factory(api_key=credential.key, base_url=config["url"], http_client=http,
                                          organization="", project="")
                else:
                    url = AGNES_CN_BASE_URL if provider == "agnes" else self.openai_url
                    client = create_openai_client(self.factory, api_key=credential.key, base_url=url)
                # 请求退避统一交给会话，避免 SDK 嵌套重试。
                if type(client).__module__.startswith("openai") and hasattr(client, "max_retries"):
                    client.max_retries = 0
                self.stack.push_async_callback(client.close)
                self.clients[provider] = (credential, client)
            client = self.clients[provider][1]
            if spec.api == CHAT_API:
                return OpenAIChatModel(client, spec.model_id, tool_definitions=self.tools)
            return ProtocolModel(spec, openai_transport(client), tool_definitions=self.tools)
        if spec.api == "bedrock-converse-stream":
            if spec not in self.bedrock or self.bedrock[spec][0] != credential:
                model = create_native_model(spec, self.tools, self.stack, credential)
                self.bedrock[spec] = (credential, model)
            return self.bedrock[spec][1]
        if provider not in self.http:
            http = httpx.AsyncClient(timeout=120, follow_redirects=False)
            self.stack.push_async_callback(http.aclose)
            self.http[provider] = http
        return create_native_model(spec, self.tools, self.stack, credential, self.http[provider])

    def select(self, spec: ModelSpec, *, allow_login: bool = False) -> RegisteredModel:
        provider = spec.provider
        if custom_id(provider) or provider in ("openai", "agnes"):
            if spec.api not in (CHAT_API, "openai-responses"):
                raise ValueError(f"模型 {spec.model_id} 暂不支持协议 {spec.api}")
        elif provider not in PROVIDERS.get(spec.api, set()):
            raise ValueError(f"提供方 {provider} 不支持协议 {spec.api}")
        try:
            self._adapter(spec, self.credentials.snapshot(provider, custom_openai_url=self.custom_openai_url))
        except CredentialError:
            if not allow_login:
                raise

        async def invoke(messages: list[dict], **options) -> dict:
            try:
                current = await self.credentials.resolve(provider, custom_openai_url=self.custom_openai_url)
                adapter = self._adapter(spec, current)
            except (ValueError, RuntimeError, OSError) as error:
                return build_model_error(error)
            reply = await adapter(messages, **options)
            if reply.get("stop_reason") == "error" and current:
                secrets = ([current.access, current.refresh] if isinstance(current, OAuthCredential)
                           else [current.key])
                for field in ("error_message", "error_code"):
                    for secret in secrets:
                        if secret and isinstance(reply.get(field), str):
                            reply[field] = reply[field].replace(secret, "***")
            return reply

        return RegisteredModel(spec, invoke)
