"""默认由 Water Agent 通过 stdio 启动，也可用 --http 独立监听本机回环地址。"""

import argparse

from mcp.server.fastmcp import FastMCP

server = FastMCP("math", log_level="WARNING")


@server.resource("math://guide/addition")
def addition() -> str:
    """加法验算指南。"""
    return "用减法验算加法：从和中减去一个加数，应得到另一个加数。"


@server.resource("math://double/{number}")
def double(number: str) -> str:
    """按 URI 中的整数返回它的两倍。"""
    return str(int(number) * 2)


@server.prompt()
def explain_add(a: str, b: str) -> str:
    """解释两个数相加并验算。"""
    return f"请解释 {a} + {b} 的计算过程，并用减法验算。"


@server.tool()
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Water Agent 数学 MCP 演示服务")
    parser.add_argument("--http", action="store_true", help="启动 Streamable HTTP 服务")
    parser.add_argument("--port", type=int, default=8000, help="HTTP 端口，默认 8000")
    args = parser.parse_args()
    if args.http:
        server.settings.port = args.port
        server.run(transport="streamable-http")
    else:
        server.run(transport="stdio")
