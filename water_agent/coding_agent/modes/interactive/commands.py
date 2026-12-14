"""交互命令解析及认证操作。"""

from collections.abc import Awaitable, Callable

from water_agent.coding_agent.session.session import AgentSession


async def auth_command(session: AgentSession, command: str, read_secret: Callable[[str], Awaitable[str]],
                        notify: Callable[[str], None]) -> None:
    auth = session.credentials
    if auth is None:
        raise ValueError("当前会话没有配置凭据管理")
    action, *args = command.split()
    if len(args) > 1:
        raise ValueError(f"用法：{action} [提供方]，不要在命令行输入密钥")
    spec = session.model_spec
    provider = args[0] if args else (spec.provider if spec else "")
    if action == "/login":
        notify("登录凭据将以明文保存到用户目录的 auth.json。")
        await auth.login(provider, read_secret=read_secret, notify=notify)
        notify(f"已保存 {provider} 的本地凭据。")
    else:
        await auth.logout(provider)
        notify(f"已删除 {provider} 的本地凭据。环境变量和临时凭据仍可能生效。")


def parse_compact(command: str) -> tuple[int, str | None]:
    """解析 /compact [--keep N] [摘要重点]。"""
    parts = command.split(maxsplit=1)
    args = parts[1].split(maxsplit=2) if len(parts) > 1 else []
    if not args or not args[0].startswith("--"):
        return 20_000, parts[1] if args else None
    usage = "用法：/compact [--keep 正整数] [摘要重点]"
    if args[0] != "--keep" or len(args) < 2 or not args[1].isdecimal():
        raise ValueError(usage)
    try:
        keep = int(args[1])
    except ValueError:
        raise ValueError(usage) from None
    if keep < 1 or (len(args) == 3 and args[2].startswith("--")):
        raise ValueError(usage)
    return keep, args[2] if len(args) == 3 else None
