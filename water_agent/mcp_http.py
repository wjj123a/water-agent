"""Streamable HTTP 的端点配置、请求头和连接生命周期。"""

import json
import os
import re
from contextlib import AsyncExitStack
from typing import Any

import httpx
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.message import SessionMessage


_RESERVED = {
    "host", "content-length", "content-type", "accept", "connection", "transfer-encoding",
    "mcp-session-id", "mcp-protocol-version", "last-event-id",
}
_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def validate_endpoint(url: str, headers: dict[str, str]) -> None:
    if not isinstance(url, str) or not url or any(c.isspace() for c in url):
        raise ValueError("MCP url 需要完整的 HTTP 或 HTTPS 地址")
    try:
        endpoint = httpx.URL(url)
    except httpx.InvalidURL:
        raise ValueError("无效的 MCP url") from None
    if not endpoint.host or endpoint.userinfo or endpoint.fragment:
        raise ValueError("MCP URL 需要主机名且不能包含用户凭据或片段")
    local = endpoint.host in ("localhost", "127.0.0.1", "::1")
    if endpoint.scheme != "https" and not (local and endpoint.scheme == "http"):
        raise ValueError("远程 MCP 地址需要 HTTPS，本机回环地址可用 HTTP")
    if not isinstance(headers, dict):
        raise ValueError("MCP headers 必须是对象")
    seen = set()
    for name, value in headers.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+", name):
            raise ValueError("无效的 MCP 请求头名称")
        if name.lower() in _RESERVED or name.lower() in seen:
            raise ValueError(f"MCP 请求头 {name} 重复或由传输层管理")
        seen.add(name.lower())
        if not isinstance(value, str) or not re.fullmatch(r"[ -~]+", value) or "${" in _ENV.sub("", value):
            raise ValueError(f"MCP 请求头 {name} 的值或环境变量格式无效")


def _resolve_headers(headers: dict[str, str]) -> dict[str, str]:
    def resolve(match: re.Match[str]) -> str:
        key = match[1]
        value = os.environ.get(key)
        if not value or not value.strip():
            raise ValueError(f"MCP 请求头缺少环境变量 {key}")
        return value

    resolved = {}
    for name, template in headers.items():
        value = _ENV.sub(resolve, template)
        if not re.fullmatch(r"[ -~]+", value) or value.strip() != value:
            raise ValueError(f"MCP 请求头 {name} 含无效字符")
        resolved[name] = value
    return resolved


class _McpHttpClient(httpx.AsyncClient):
    """把失败的 POST 关联回本次 JSON-RPC 请求，防止 SDK 的后台任务取消整个 Agent。"""

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        if request.method != "POST":
            return await super().send(request, **kwargs)
        try:
            response = await super().send(request, **kwargs)
            if response.is_success:
                return response
            # 仅报告状态码，不转发服务端错误页、请求头或重定向地址。
            message = f"MCP HTTP {response.status_code}"
            await response.aclose()
        except httpx.TimeoutException:
            message = "MCP HTTP 请求超时"
        except httpx.RequestError as error:
            message = f"MCP HTTP 连接失败（{type(error).__name__}）"
        payload = json.loads(request.content)
        if "id" not in payload:
            # 通知不带 ID，不能构造配对的 JSON-RPC 错误。
            raise RuntimeError(message)
        return httpx.Response(200, request=request, json={
            "jsonrpc": "2.0", "id": payload["id"], "error": {"code": -32000, "message": message},
        })


async def open_http(
    stack: AsyncExitStack, url: str, headers: dict[str, str], timeout: float,
) -> tuple[MemoryObjectReceiveStream[SessionMessage | Exception], MemoryObjectSendStream[SessionMessage]]:
    http = await stack.enter_async_context(_McpHttpClient(headers=_resolve_headers(headers), timeout=timeout))
    read, write, _ = await stack.enter_async_context(streamable_http_client(url, http_client=http))
    return read, write
