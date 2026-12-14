"""由 Water Agent 作为独立进程启动，标准输出留给 MCP 协议。"""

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
    server.run(transport="stdio")
