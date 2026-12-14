"""MCP 连接声明及配置文件校验。"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class McpServer:
    command: str | None = None
    args: tuple[str, ...] = ()
    timeout: float = 60
    url: str | None = field(default=None, kw_only=True)
    headers: dict[str, str] = field(default_factory=dict, kw_only=True, repr=False)

    def __post_init__(self) -> None:
        if type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("MCP timeout 必须是正数，单位为秒")
        if self.url is not None:
            from water_agent.coding_agent.mcp.http import validate_endpoint

            if self.command is not None or self.args:
                raise ValueError("MCP url 不能与 command 或 args 一起使用")
            validate_endpoint(self.url, self.headers)
        else:
            if not isinstance(self.command, str) or not self.command.strip():
                raise ValueError("MCP command 必须是非空的可执行文件名")
            if not isinstance(self.args, tuple) or not all(isinstance(arg, str) for arg in self.args):
                raise ValueError("MCP args 必须只包含字符串")
            if self.headers:
                raise ValueError("stdio 服务不接受 HTTP headers")


def load_mcp_config(path: Path) -> dict[str, McpServer]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("mcpServers"), dict):
        raise ValueError(f"{path} 需要 mcpServers 对象")
    servers = {}
    for name, entry in data["mcpServers"].items():
        if not isinstance(entry, dict) or ("url" in entry) == ("command" in entry):
            raise ValueError(f"MCP 服务 {name} 需要指定 command 或 url 其中一项")
        http = "url" in entry
        if "type" in entry and entry["type"] not in (("http", "streamable-http") if http else ("stdio",)):
            raise ValueError(f"MCP 服务 {name} 的 type 与传输方式不匹配")
        allowed = {"url", "headers"} if http else {"command", "args"}
        unknown = entry.keys() - allowed - {"type", "timeout"}
        if unknown:
            raise ValueError(f"MCP 服务 {name} 暂不支持字段 {', '.join(sorted(unknown))}")
        if http:
            servers[name] = McpServer(url=entry["url"], headers=entry.get("headers", {}),
                                      timeout=entry.get("timeout", 60))
            continue
        args = entry.get("args", [])
        if not isinstance(args, list):
            raise ValueError(f"MCP 服务 {name} 的 args 必须是数组")
        servers[name] = McpServer(entry["command"], tuple(args), entry.get("timeout", 60))
    return servers
