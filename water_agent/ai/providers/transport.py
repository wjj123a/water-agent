"""原生协议传输。各提供方有独立凭据来源，不将请求头合并到模型描述中。"""

import asyncio
import json
import os
import re
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import AsyncExitStack
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from water_agent.ai.auth import ApiKeyCredential, Credential, OAuthCredential
from water_agent.ai.auth.environment import environment_credential
from water_agent.ai.models import ModelSpec
from water_agent.ai.providers import ProtocolModel, Transport
from water_agent.ai.providers.base import ProviderError


def _env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"缺少环境变量 {name}")
    return value


def _base(url: str) -> str:
    parts = urlsplit(url)
    local = parts.hostname in ("localhost", "127.0.0.1", "::1")
    if (not parts.hostname or parts.username or parts.password or parts.query or parts.fragment or
            not (parts.scheme == "https" or (local and parts.scheme == "http"))):
        raise ValueError("服务地址需要 HTTPS 或本机 HTTP，不能携带凭据、查询参数或片段")
    return url.rstrip("/")


def _plain(event) -> dict:
    if isinstance(event, dict):
        return event
    return event.model_dump(mode="json", exclude_none=True)


def openai_transport(client) -> Transport:
    async def send(payload: dict, stream: bool) -> AsyncGenerator[dict, None]:
        response = await client.responses.create(**payload)
        if not stream:
            yield _plain(response)
            return
        try:
            async for event in response:
                yield _plain(event)
        finally:
            close = getattr(response, "aclose", None) or getattr(response, "close", None)
            if close:
                await close()
    return send


async def _sse(response: httpx.Response) -> AsyncIterator[dict]:
    data: list[str] = []
    event = ""

    def parse() -> dict:
        item = json.loads("\n".join(data))
        if not isinstance(item, dict):
            raise ValueError("SSE 事件必须是 JSON 对象")
        if event and "type" not in item and "event_type" not in item:
            item["type"] = event
        return item

    async for line in response.aiter_lines():
        if not line:
            if data:
                if data == ["[DONE]"]:
                    return
                yield parse()
            data.clear()
            event = ""
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif line.startswith("event:"):
            event = line[6:].strip()
    if data and data != ["[DONE]"]:
        yield parse()


def _vertex_token() -> str:
    import google.auth
    from google.auth.transport.requests import Request

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    credentials.refresh(Request())
    return credentials.token


def _endpoint(spec: ModelSpec, credential: Credential | None = None) -> tuple[str, dict[str, str]]:
    api = spec.api
    credential = credential or environment_credential(spec.provider)
    key = credential.access if isinstance(credential, OAuthCredential) else (credential.key if credential else None)
    scoped = (credential.env or {}) if isinstance(credential, ApiKeyCredential) else {}

    def setting(name: str) -> str:
        return scoped.get(name) or _env(name)

    if not key and api != "google-vertex":
        raise ValueError("缺少提供方凭据")
    if api == "anthropic-messages":
        return "https://api.anthropic.com/v1/messages", {
            "x-api-key": str(key), "anthropic-version": "2023-06-01"}
    if api == "mistral-conversations":
        return "https://api.mistral.ai/v1/chat/completions", {"Authorization": f"Bearer {key}"}
    if api == "azure-openai-responses":
        base = (scoped.get("AZURE_OPENAI_BASE_URL") or scoped.get("AZURE_OPENAI_ENDPOINT")
                or os.getenv("AZURE_OPENAI_BASE_URL") or os.getenv("AZURE_OPENAI_ENDPOINT"))
        if not base:
            resource = setting("AZURE_OPENAI_RESOURCE_NAME")
            if not re.fullmatch(r"[a-zA-Z0-9-]+", resource):
                raise ValueError("Azure 资源名无效")
            base = f"https://{resource}.openai.azure.com"
        base = _base(base).removesuffix("/responses")
        if urlsplit(base).path in ("", "/openai"):
            base = base.removesuffix("/openai") + "/openai/v1"
        return base + "/responses", {"api-key": str(key)}
    if api == "openai-codex-responses":
        account = (credential.extra.get("accountId") if isinstance(credential, OAuthCredential)
                   else setting("OPENAI_CODEX_ACCOUNT_ID"))
        if not isinstance(account, str) or not account.strip() or not account.isprintable():
            raise ValueError("缺少有效的 Codex 账号标识")
        return "https://chatgpt.com/backend-api/codex/responses", {
            "Authorization": f"Bearer {key}",
            "chatgpt-account-id": account,
            "OpenAI-Beta": "responses=experimental", "originator": "water_agent",
        }
    if api == "pi-messages":
        return _base(setting("PI_MESSAGES_BASE_URL")) + "/messages", {"Authorization": f"Bearer {key}"}
    google = "https://generativelanguage.googleapis.com/v1beta"
    if api == "google-interactions":
        if spec.provider == "google-ai-ultra":
            return google + "/interactions:createPerUserQuota", {
                "Authorization": f"Bearer {key}"}
        return google + "/interactions", {"x-goog-api-key": str(key)}
    model = quote(spec.model_id.removeprefix("models/"), safe="")
    if api == "google-generative-ai":
        return f"{google}/models/{model}", {"x-goog-api-key": str(key)}
    if api == "google-vertex":
        if key:
            return f"https://aiplatform.googleapis.com/v1/publishers/google/models/{model}", {"x-goog-api-key": key}
        project = quote(os.getenv("GOOGLE_CLOUD_PROJECT") or _env("GCLOUD_PROJECT"), safe="")
        location = _env("GOOGLE_CLOUD_LOCATION")
        if not re.fullmatch(r"[a-z0-9-]+", location):
            raise ValueError("Google Cloud 区域名无效")
        prefix = "" if location == "global" else location + "-"
        base = f"https://{prefix}aiplatform.googleapis.com/v1/projects/{project}/locations/{location}"
        access = os.getenv("GOOGLE_CLOUD_ACCESS_TOKEN")
        return f"{base}/publishers/google/models/{model}", {"Authorization": "Bearer " + access} if access else {}
    raise ValueError(f"不支持的 HTTP 协议 {api}")


def _redact_error(event: dict, headers: dict[str, str]) -> dict:
    """HTTP 和 SSE 错误都可能回显认证头，避免将其存进会话。"""
    detail = event.get("error") or (event.get("response") or {}).get("error")
    if not detail and event.get("type", event.get("event_type")) != "error":
        return event
    if not isinstance(detail, dict):
        detail = event
    for name, value in headers.items():
        if name.lower() == "accept":
            continue
        secret = value.removeprefix("Bearer ")
        for key in ("message", "errorMessage", "code", "status", "type"):
            if isinstance(detail.get(key), str) and secret in detail[key]:
                detail[key] = detail[key].replace(secret, "***")
    return event


def http_transport(
    spec: ModelSpec, client: httpx.AsyncClient | None = None, *, stack: AsyncExitStack | None = None,
    credential: Credential | None = None,
) -> Transport:
    base, auth = _endpoint(spec, credential)
    if client is None:
        if stack is None:
            raise ValueError("创建 HTTP 客户端需要提供资源管理器")
        client = httpx.AsyncClient(timeout=120, follow_redirects=False)
        stack.push_async_callback(client.aclose)

    async def send(payload: dict, stream: bool) -> AsyncGenerator[dict, None]:
        url = base
        if spec.api in ("google-generative-ai", "google-vertex"):
            url += ":streamGenerateContent?alt=sse" if stream else ":generateContent"
        headers = dict(auth)
        if spec.api == "google-vertex" and not headers:
            headers["Authorization"] = "Bearer " + await asyncio.to_thread(_vertex_token)
        headers["accept"] = "text/event-stream" if stream else "application/json"
        async with client.stream("POST", url, json=payload, headers=headers) as response:
            if response.is_error:
                body = await response.aread()
                try:
                    value = json.loads(body)
                    detail = value.get("error", value)
                    code = detail.get("code") or detail.get("type") or detail.get("status")
                    message = str(detail.get("message") or response.reason_phrase)
                except (ValueError, AttributeError):
                    code, message = None, response.reason_phrase
                error = _redact_error({"type": "error", "message": message, "code": code}, headers)
                failure = ProviderError(f"HTTP {response.status_code} {error['message']}",
                                        str(error["code"]) if code else None)
                failure.status_code = response.status_code
                failure.response = response
                raise failure
            response.raise_for_status()
            if stream and "application/json" not in response.headers.get("content-type", ""):
                async for event in _sse(response):
                    yield _redact_error(event, headers)
            else:
                data = json.loads(await response.aread())
                for item in data if isinstance(data, list) else [data]:
                    yield _redact_error(item, headers)
    return send


class BedrockTransport:
    """让 botocore 处理 AWS 签名、凭据链和二进制事件帧。"""

    def __init__(self, profile: str | None = None) -> None:
        self.client: Any = None
        self.profile = profile

    def _client(self) -> Any:
        from botocore.config import Config  # type: ignore[import-untyped]
        from botocore.session import get_session  # type: ignore[import-untyped]
        region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
        session = get_session()
        if self.profile:
            session.set_config_variable("profile", self.profile)
        return session.create_client("bedrock-runtime", region_name=region, config=Config(retries={"total_max_attempts": 1}))

    async def __call__(self, payload: dict, stream: bool) -> AsyncGenerator[dict, None]:
        if self.client is None:
            self.client = await asyncio.to_thread(self._client)
        if not stream:
            yield await asyncio.to_thread(self.client.converse, **payload)
            return
        result = await asyncio.to_thread(self.client.converse_stream, **payload)
        body = result["stream"]
        try:
            iterator = iter(body)
            while (event := await asyncio.to_thread(next, iterator, None)) is not None:
                yield event
        finally:
            await asyncio.to_thread(body.close)

    async def aclose(self) -> None:
        if self.client is not None:
            await asyncio.to_thread(self.client.close)


PROVIDERS = {
    "azure-openai-responses": {"azure", "azure-openai"},
    "openai-codex-responses": {"openai-codex"},
    "anthropic-messages": {"anthropic"},
    "bedrock-converse-stream": {"amazon-bedrock", "bedrock"},
    "google-generative-ai": {"google"},
    "google-vertex": {"google-vertex"},
    "google-interactions": {"google-ai-ultra", "google"},
    "mistral-conversations": {"mistral"},
    "pi-messages": {"pi", "radius"},
}


def create_native_model(spec: ModelSpec, tools: list[dict], stack: AsyncExitStack,
                        credential: Credential | None = None, client: httpx.AsyncClient | None = None) -> ProtocolModel:
    if spec.provider not in PROVIDERS.get(spec.api, set()):
        raise ValueError(f"提供方 {spec.provider} 不支持协议 {spec.api}")
    send: Transport
    if spec.api == "bedrock-converse-stream":
        profile = (credential.env or {}).get("AWS_PROFILE") if isinstance(credential, ApiKeyCredential) else None
        bedrock = BedrockTransport(profile)
        stack.push_async_callback(bedrock.aclose)
        send = bedrock
    else:
        send = http_transport(spec, client, stack=stack, credential=credential)
    return ProtocolModel(spec, send, tool_definitions=tools)
