"""在用户或模型明确请求时，读取 MCP 资源或展开提示词。"""

from __future__ import annotations

import json
import shlex
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp import ClientSession
    from mcp.types import ServerCapabilities

    from water_agent.coding_agent.extensions import ExtensionAPI


MCP_COMMANDS = {"mcp-resources", "mcp-resource-templates", "mcp-read", "mcp-prompts", "mcp-prompt"}
RESOURCE_TOOLS = {"list_mcp_resources", "list_mcp_resource_templates", "read_mcp_resource"}


def is_mcp_command(text: str) -> bool:
    return text.startswith("/") and text.split(maxsplit=1)[0][1:] in MCP_COMMANDS


@dataclass
class Connection:
    client: ClientSession
    capabilities: ServerCapabilities


async def pages(fetch: Callable[..., Any]) -> AsyncIterator[Any]:
    """工具、资源、URI 模板和提示词共用一套分页规则。"""
    from mcp.types import PaginatedRequestParams

    seen: set[str] = set()
    params = None
    while True:
        page = await fetch(params=params)
        yield page
        cursor = page.nextCursor
        if not cursor:
            return
        if cursor in seen:
            raise ValueError("MCP 列表返回了重复的分页游标")
        seen.add(cursor)
        params = PaginatedRequestParams(cursor=cursor)


class McpContext:
    def __init__(
        self, names: tuple[str, ...], connect: Callable[[str], AbstractAsyncContextManager[Connection]],
    ):
        self._names = names
        self._connect = connect

    async def _list(self, server: str | None, kind: str) -> list[dict]:
        items = []
        for name in self._names if server is None else (server,):
            async with self._connect(name) as peer:
                fetch: Callable[..., Any]
                if kind == "prompts":
                    if peer.capabilities.prompts is None:
                        continue
                    fetch = peer.client.list_prompts
                elif peer.capabilities.resources is None:
                    continue
                elif kind == "resources":
                    fetch = peer.client.list_resources
                else:
                    fetch = peer.client.list_resource_templates
                async for page in pages(fetch):
                    for item in getattr(page, kind):
                        metadata = item.model_dump(mode="json", exclude_none=True, include={
                            "name", "title", "description", "uri", "uriTemplate", "mimeType", "arguments",
                        })
                        items.append({"server": name, **metadata})
        return items

    async def list_resources(self, server: str | None = None) -> list[dict]:
        return await self._list(server, "resources")

    async def list_resource_templates(self, server: str | None = None) -> list[dict]:
        return await self._list(server, "resourceTemplates")

    async def list_prompts(self, server: str | None = None) -> list[dict]:
        return await self._list(server, "prompts")

    async def read_resource(self, server: str, uri: str) -> list[dict]:
        from pydantic import AnyUrl

        async with self._connect(server) as peer:
            if peer.capabilities.resources is None:
                raise ValueError(f"MCP 服务 {server} 未提供资源")
            result = await peer.client.read_resource(AnyUrl(uri))
            if any(not hasattr(item, "text") for item in result.contents):
                raise ValueError("当前只支持读取 MCP 文本资源")
            return [item.model_dump(mode="json", exclude_none=True, include={"uri", "text", "mimeType"})
                    for item in result.contents]

    async def get_prompt(self, server: str, name: str, arguments: dict[str, str]) -> list[dict]:
        async with self._connect(server) as peer:
            if peer.capabilities.prompts is None:
                raise ValueError(f"MCP 服务 {server} 未提供提示词")
            async for page in pages(peer.client.list_prompts):
                prompt = next((p for p in page.prompts if p.name == name), None)
                if prompt is not None:
                    break
            else:
                raise ValueError(f"未知 MCP 提示词 {server}/{name}")
            specs = {arg.name: arg for arg in prompt.arguments or []}
            for key, spec in specs.items():
                if spec.required and key not in arguments:
                    raise ValueError(f"MCP 提示词缺少参数 {key}")
            for key, value in arguments.items():
                if key not in specs or not isinstance(value, str):
                    raise ValueError(f"无效的 MCP 提示词参数 {key}")
            result = await peer.client.get_prompt(name, arguments)

        messages = []
        for item in result.messages:
            block = item.content
            if block.type == "text":
                text = block.text
            elif block.type == "resource" and hasattr(block.resource, "text"):
                text = block.resource.text
            else:
                raise ValueError("当前只支持文本和嵌入文本资源的 MCP 提示词")
            message: dict = {"role": item.role, "content": [{"type": "text", "text": text}]}
            if item.role == "assistant":
                message["stop_reason"] = "stop"
            messages.append(message)
        if not messages:
            raise ValueError("MCP 提示词未返回消息")
        return messages

    async def expand(self, text: str) -> list[dict]:
        parts = shlex.split(text)
        if len(parts) < 3:
            raise ValueError("用法 /mcp-prompt 服务 提示词名 [参数名=值 ...]")
        arguments: dict[str, str] = {}
        for part in parts[3:]:
            key, sep, value = part.partition("=")
            if not sep or not key or key in arguments:
                raise ValueError("提示词参数应为不重复的 参数名=值")
            arguments[key] = value
        return await self.get_prompt(parts[1], parts[2], arguments)

    async def preview(self, text: str) -> str:
        command, *args = shlex.split(text)
        if command == "/mcp-read":
            if len(args) != 2:
                raise ValueError("用法 /mcp-read 服务 URI")
            return "\n".join(item["text"] for item in await self.read_resource(args[0], args[1]))
        if len(args) > 1:
            raise ValueError(f"用法 {command} [服务]")
        fetch = {"/mcp-resources": self.list_resources, "/mcp-resource-templates": self.list_resource_templates,
                 "/mcp-prompts": self.list_prompts}[command]
        return json.dumps(await fetch(args[0] if args else None), ensure_ascii=False, indent=2)

    def register_resource_tools(self, api: ExtensionAPI, enabled_tools: list[str] | None) -> None:
        async def resources(server: str | None = None) -> list[dict]:
            return [{"type": "text", "text": json.dumps(await self.list_resources(server), ensure_ascii=False)}]

        async def templates(server: str | None = None) -> list[dict]:
            return [{"type": "text", "text": json.dumps(await self.list_resource_templates(server), ensure_ascii=False)}]

        async def read(server: str, uri: str) -> list[dict]:
            return [{"type": "text", "text": item["text"]} for item in await self.read_resource(server, uri)]

        for name, description, execute in (
            ("list_mcp_resources", "列出 MCP 资源的名称、服务和 URI，可指定 server。", resources),
            ("list_mcp_resource_templates", "列出 MCP 资源 URI 模板，可指定 server。", templates),
            ("read_mcp_resource", "按服务名和具体 URI 读取 MCP 文本资源。", read),
        ):
            if enabled_tools is not None and name not in enabled_tools:
                continue
            properties = {"server": {"type": "string", "minLength": 1}}
            required = []
            if name == "read_mcp_resource":
                properties["uri"] = {"type": "string", "minLength": 1}
                required = ["server", "uri"]
            api.register_tool({"name": name, "description": description, "parameters": {
                "type": "object", "properties": properties, "required": required,
            }}, execute)
