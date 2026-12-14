"""把显式配置的本地 MCP 服务映射为会话内的扩展工具。"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from water_agent.extensions import ExtensionAPI
from water_agent.mcp_context import Connection, McpContext, RESOURCE_TOOLS, pages

if TYPE_CHECKING:
    from mcp import ClientSession
    from mcp.types import Tool


@dataclass(frozen=True)
class McpServer:
    command: str
    args: tuple[str, ...] = ()
    timeout: float = 60

    def __post_init__(self) -> None:
        if not isinstance(self.command, str) or not self.command.strip():
            raise ValueError("MCP command 必须是非空的可执行文件名")
        if not isinstance(self.args, tuple) or not all(isinstance(arg, str) for arg in self.args):
            raise ValueError("MCP args 必须只包含字符串")
        if type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("MCP timeout 必须是正数，单位为秒")


def load_mcp_config(path: Path) -> dict[str, McpServer]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("mcpServers"), dict):
        raise ValueError(f"{path} 需要 mcpServers 对象")
    servers = {}
    for name, entry in data["mcpServers"].items():
        if not isinstance(entry, dict) or entry.get("type", "stdio") != "stdio" or "command" not in entry:
            raise ValueError(f"MCP 服务 {name} 需要本地 stdio command")
        unknown = entry.keys() - {"type", "command", "args", "timeout"}
        if unknown:
            raise ValueError(f"MCP 服务 {name} 暂不支持字段 {', '.join(sorted(unknown))}")
        args = entry.get("args", [])
        if not isinstance(args, list):
            raise ValueError(f"MCP 服务 {name} 的 args 必须是数组")
        servers[name] = McpServer(entry["command"], tuple(args), entry.get("timeout", 60))
    return servers


def _register_tool(api: ExtensionAPI, client: ClientSession, name: str, tool: Tool) -> None:
    from jsonschema import Draft202012Validator
    from referencing import Registry

    # 限制引用解析在本地，避免校验参数时访问服务声明的外部 URL。
    schema = tool.inputSchema
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema, registry=Registry())

    def validate(arguments: object) -> dict:
        if not isinstance(arguments, dict):
            raise ValueError(f"{name} 的参数必须为对象")
        error = next(validator.iter_errors(arguments), None)
        if error is not None:
            raise ValueError(f"{name} {error.json_path} {error.message}")
        return deepcopy(arguments)

    async def execute(**arguments: object) -> list[dict]:
        result = await client.call_tool(tool.name, arguments)
        blocks = [{"type": "text", "text": item.text} for item in result.content if item.type == "text"]
        if not blocks and result.structuredContent is not None:
            blocks.append({"type": "text", "text": json.dumps(result.structuredContent, ensure_ascii=False)})
        if result.isError:
            raise RuntimeError("\n".join(block["text"] for block in blocks) or f"{name} 执行失败")
        if not blocks and result.content:
            raise ValueError(f"{name} 未返回可用的文本或结构化结果")
        return blocks

    api.register_tool(
        {"name": name, "description": tool.description or tool.name, "parameters": schema},
        execute, validator=validate,
    )


async def _open(stack: AsyncExitStack, server: McpServer, cwd: Path) -> Connection:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable if server.command == "python" else server.command,
        args=list(server.args), cwd=cwd,
    )
    read, write = await stack.enter_async_context(stdio_client(params, errlog=sys.__stderr__ or sys.stderr))
    client = await stack.enter_async_context(
        ClientSession(read, write, read_timeout_seconds=timedelta(seconds=server.timeout))
    )
    initialized = await client.initialize()
    return Connection(client, initialized.capabilities)


@asynccontextmanager
async def connect_mcp(
    api: ExtensionAPI, servers: dict[str, McpServer], enabled_tools: list[str] | None,
) -> AsyncIterator[McpContext]:
    prefixes = {}
    for name, server in servers.items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(f"无效的 MCP 服务名 {name!r}")
        prefix = f"mcp__{name.replace('-', '_')}__"
        if prefix in prefixes:
            raise ValueError(f"MCP 服务名称冲突 {name}")
        prefixes[prefix] = name

    peers: dict[str, Connection] = {}
    closed = False

    @asynccontextmanager
    async def use_server(name: str) -> AsyncIterator[Connection]:
        if closed:
            raise RuntimeError("MCP 会话已关闭")
        if name not in servers:
            raise ValueError(f"未知 MCP 服务 {name}")
        # SDK 默认不启用工具。用户显式取资源或提示词时才临时连接，退出时在原任务关闭。
        temporary = AsyncExitStack()
        try:
            yield peers.get(name) or await _open(temporary, servers[name], api.cwd)
        except (ValueError, RuntimeError):
            raise
        except Exception as error:
            raise RuntimeError(f"MCP 服务 {name} 请求失败，{error}") from error
        finally:
            await temporary.aclose()

    # 在同一个任务中反向关闭会话和传输层，避免 SDK 任务组包装调用方的异常。
    stack = AsyncExitStack()
    try:
        context = McpContext(tuple(servers), use_server)
        allow_resources = enabled_tools is None or not RESOURCE_TOOLS.isdisjoint(enabled_tools)
        for prefix, name in prefixes.items():
            allow_tools = enabled_tools is None or any(t.startswith(prefix) for t in enabled_tools)
            if not allow_tools and not allow_resources:
                continue
            try:
                peer = peers[name] = await _open(stack, servers[name], api.cwd)
                if allow_tools and peer.capabilities.tools is not None:
                    async for page in pages(peer.client.list_tools):
                        for tool in page.tools:
                            alias = prefix + re.sub(r"[^a-zA-Z0-9_]", "_", tool.name)
                            if enabled_tools is None or alias in enabled_tools:
                                _register_tool(api, peer.client, alias, tool)
            except Exception as error:
                raise RuntimeError(f"MCP 服务 {name} 启动或发现工具失败，{error}") from error
        if allow_resources and any(peer.capabilities.resources is not None for peer in peers.values()):
            context.register_resource_tools(api, enabled_tools)
        yield context
    finally:
        closed = True
        await stack.aclose()
