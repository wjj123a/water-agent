import asyncio
import inspect
import os
import stat
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

from water_agent.agent.result import AgentResult
from water_agent.agent_session import AgentSession
from water_agent.mcp_context import is_mcp_command
from water_agent.modes.events import EventDispatcher
from water_agent.modes.streaming import TextStreamPrinter, ToolStatusPrinter, write_stdout_line
from water_agent.modes.tree import build_tree_rows
from water_agent.packages import PackageResources
from water_agent.skills import expand_skill_command
from water_agent.themes import SYSTEM, Theme
from water_agent.tui import TerminalUI
from water_agent.tui.commands import browse
from water_agent.tui.settings import LiveSettings, TrustRevoked


Reader = Callable[[str], str | Awaitable[str]]


async def _read_secret(prompt: str) -> str:
    if not sys.stdin.isatty():
        raise RuntimeError("请输入交互终端进行登录，不能从管道读取密钥")
    from prompt_toolkit import PromptSession

    # 独立的密码输入会话，不复用普通命令的历史记录。
    return await PromptSession[str]().prompt_async(prompt, is_password=True)


async def _auth_command(session: AgentSession, command: str, read_secret: Callable[[str], Awaitable[str]],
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


def _parse_compact(command: str) -> tuple[int, str | None]:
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


def _is_input_file() -> bool:
    # Windows 管道也可能报告 seekable() 为 True，优先使用文件描述符的类型。
    try:
        return stat.S_ISREG(os.fstat(sys.stdin.fileno()).st_mode)
    except (OSError, AttributeError):
        return sys.stdin.seekable()


async def _read_input(read_line: Reader, prompt: str = "你：") -> str:
    try:
        if inspect.iscoroutinefunction(read_line):
            return await read_line(prompt)
        value = await asyncio.to_thread(read_line, prompt)
        return await value if inspect.isawaitable(value) else value
    except KeyboardInterrupt:
        return "/cancel"


async def run_interactive(
    session: AgentSession,
    *,
    read_line: Reader = input,
    read_secret: Callable[[str], Awaitable[str]] = _read_secret,
    write_line: Callable[[str], None] = write_stdout_line,
    write_chunk: Callable[[str], None] | None = None,
    packages: PackageResources | None = None,
    themes: dict[str, Theme] | None = None,
    theme_name: str = "system",
    color: bool = False,
    ui: TerminalUI | None = None,
    directory: Path | None = None,
    live: LiveSettings | None = None,
) -> None:
    available = {"system": SYSTEM, **(themes or {})}
    theme = available.get(theme_name, SYSTEM)
    if ui:
        ui.configure(session, theme, list(available))
        ui.header()

    def plain(value: str) -> str:
        # 终端开启原始颜色输出时，只允许界面生成转义符。
        return value.replace("\x1b", "?") if color else value

    def paint(role: str, value: str) -> str:
        return theme.paint(role, plain(value)) if color and not ui else value

    def print_answer(event: dict) -> None:
        if "text" in event:
            write_line(paint("assistant", "Agent：") + plain(event["text"]))

    def print_compaction(event: dict) -> None:
        if event["type"] == "context_overflow":
            notify("模型服务报告上下文超限，正在检查能否压缩后重试。")
        elif event["type"] == "auto_compaction_start":
            notify("正在自动压缩历史。")
        elif event["node_id"] is not None:
            notify("自动压缩完成，继续当前任务。")

    def print_tool(event: dict) -> None:
        role = "tool"
        if event["type"] == "tool_execution_end":
            role = "error" if event["is_error"] or event.get("cancelled") else "success"
        ToolStatusPrinter(lambda line: write_line(paint(role, line)))(event)

    handlers: dict[str, Callable[[dict], None]] = {
        "auto_retry_start": lambda e: notify(
            f"将在 {e['delay_ms'] / 1000:g} 秒后重试（{e['attempt']}/{e['max_attempts']}），可输入 /cancel。"),
        "reasoning_summary": lambda e: notify(f"推理摘要：{e['text']}"),
        "tool_execution_start": print_tool,
        "tool_execution_update": print_tool,
        "tool_execution_end": print_tool,
        "message_end": print_answer,
        "context_overflow": print_compaction,
        "auto_compaction_start": print_compaction,
        "auto_compaction_end": print_compaction,
    }
    printer = TextStreamPrinter(write_chunk, prefix=paint("assistant", "Agent：")) if write_chunk and not ui else None
    if printer is not None:
        def print_delta(event: dict) -> None:
            assert printer is not None
            printer({**event, "delta": plain(event["delta"])})

        handlers["text_delta"] = print_delta
        handlers["message_end"] = printer
    if ui:
        for kind in ("agent_start", "agent_end", "turn_end", "text_delta", "message_end",
                     "tool_execution_start", "tool_execution_update", "tool_execution_end"):
            handlers[kind] = ui.handle
    handle_event = EventDispatcher(handlers)

    def notify(value: str, role: str = "notice") -> None:
        if ui:
            ui.renderer.line(value, role)
            return
        if printer is not None:
            printer.finish_line()
        write_line(paint(role, value))

    async def submit(text: str) -> None:
        try:
            history = await session.prompt(text, on_event=handle_event, stream_text=write_chunk is not None)
        except Exception as error:
            notify(f"错误：{error}", "error")
            return

        result = AgentResult.from_history(history)
        if result.error is not None:
            notify(f"错误：{result.error}", "error")

    # 压缩期间没有运行中的 Agent 消费引导消息，先单独收集待发输入。
    compaction_queue: list[tuple[str, bool]] | None = None

    async def compact(keep: int, focus: str | None) -> None:
        nonlocal compaction_queue
        queued: list[tuple[str, bool]] = []
        compaction_queue = queued
        notify(f"正在压缩会话，目标保留最近 {keep} 个 token。可输入 /cancel 取消。")
        try:
            node_id = await session.compact(keep_recent_tokens=keep, custom_instructions=focus)
        except Exception as error:
            notify(f"压缩失败：{error}")
        else:
            if node_id is None:
                notify("当前没有可压缩的旧消息，无需压缩。")
            else:
                notify("压缩完成，摘要已保存。输入 /tree 可查看压缩节点。")
        finally:
            compaction_queue = None

        if queued:
            first, _ = queued[0]
            for value, follow in queued[1:]:
                if follow:
                    session.follow_up(value)
                else:
                    session.steer(value)
            await submit(first)

    navigating = False

    async def switch_tree(target: str, number: int, summarize: bool, focus: str | None) -> None:
        nonlocal navigating
        navigating = True
        try:
            selected = await session.navigate_tree(target, summarize=summarize, custom_instructions=focus)
            if ui and selected is not None:
                ui.last_batch.clear()
            if selected is None:
                notify("已保留当前分支。")
            elif selected == target:
                notify(f"当前节点为 {number}，下一条消息将从这里继续。")
            else:
                notify(f"已在节点 {number} 后保存分支摘要，下一条消息将从摘要继续。")
        except Exception as error:
            notify(f"切换失败：{error}", "error")
        finally:
            navigating = False

    # 重定向的普通文件是预录脚本，按行等待每次回答。终端和管道允许实时干预。
    scripted = read_line is input and _is_input_file()
    tree_rows: list[tuple[str, str]] = []
    tree_action = ""
    tree_focus = None
    reading: asyncio.Task[str] | None = None
    running: asyncio.Task[None] | None = None
    try:
        while True:
            if running is not None and (running.done() or scripted):
                await running
                running = None
            if reading is None:
                prompt = "节点编号（回车或 q 取消）> " if tree_rows else "你："
                reading = asyncio.create_task(_read_input(read_line, paint("user", prompt)))
            if running is not None:
                await asyncio.wait((reading, running), return_when=asyncio.FIRST_COMPLETED)
                if running.done():
                    running.result()
                    running = None
            try:
                text = await reading
            except EOFError:
                return
            reading = None

            command = text.strip()
            if command == "/exit":
                return
            if navigating and command != "/cancel":
                notify("分支正在切换，请等待完成或输入 /cancel。")
                continue
            if tree_rows:
                if command.lower() in ("", "q", "/cancel"):
                    tree_rows = []
                    notify("已取消选择。")
                    continue
                number = 0
                if command.isdecimal() and len(command) <= len(str(len(tree_rows))):
                    number = int(command)
                if not 1 <= number <= len(tree_rows):
                    notify(f"请输入 1 到 {len(tree_rows)} 之间的节点编号。")
                    continue
                target, _ = tree_rows[number - 1]
                tree_rows = []
                if tree_action != "/fork":
                    summarize = tree_action == "/tree --summary"
                    if summarize:
                        notify("正在准备分支摘要，可输入 /cancel 取消。")
                    running = asyncio.create_task(switch_tree(target, number, summarize, tree_focus))
                    await asyncio.sleep(0)
                    continue
                try:
                    path = session.fork(target)
                except (ValueError, RuntimeError, OSError) as error:
                    notify(f"复制失败：{error}")
                else:
                    if ui:
                        ui.last_batch.clear()
                    notify(f"已切换到独立会话 {path.name}，请继续提问。")
                continue
            if not command:
                continue
            action = command.split(maxsplit=1)[0]
            if command == "/models" or action in (
                "/trust", "/settings", "/reload", "/help", "/name", "/tags", "/stats", "/sessions", "/copy", "/expand"
            ):
                if running is not None and action not in ("/help", "/expand", "/stats", "/copy"):
                    notify("请等待当前任务结束或先输入 /cancel。")
                    continue
                try:
                    if action in ("/trust", "/settings", "/reload"):
                        if live is None:
                            raise ValueError("当前入口未配置资源重载。")
                        result = await live.apply(command)
                        session = live.session
                        packages, available = live.resources.packages, live.resources.themes
                        theme = available[live.resources.theme]
                        if ui:
                            ui.configure(session, theme, list(available))
                        if printer:
                            printer.prefix = paint("assistant", "Agent：")
                        notify(result)
                    else:
                        await browse(command, session, directory, ui, lambda label: _read_input(read_line, label), notify)
                except TrustRevoked as error:
                    notify(str(error), "error")
                    return
                except EOFError:
                    return
                except Exception as error:
                    notify(f"操作失败：{error}", "error")
                continue
            if command.split(maxsplit=1)[0] in ("/login", "/logout"):
                if running is not None:
                    notify("请等待当前任务结束或先输入 /cancel。")
                    continue
                try:
                    await _auth_command(session, command, read_secret, notify)
                except (EOFError, KeyboardInterrupt):
                    notify("已取消登录。")
                except (ValueError, RuntimeError, OSError) as error:
                    notify(f"凭据操作失败：{error}", "error")
                continue
            if command == "/usage":
                notify(session.usage_stats.format())
                continue
            if command.split(maxsplit=1)[0] == "/thinking":
                args = command.split()[1:]
                try:
                    if len(args) > 2 or (len(args) == 2 and not args[1].isdecimal()):
                        raise ValueError("用法：/thinking [等级] [预算]")
                    if args:
                        if running is not None:
                            raise RuntimeError("请等待任务结束后再切换推理等级")
                        session.set_thinking(args[0], int(args[1]) if len(args) == 2 else None)
                    levels = session.model_spec.thinking_levels if session.model_spec else ()
                    current = session.model_options
                    notify(f"当前推理等级：{current.thinking or '默认'}，预算：{current.thinking_budget or '默认'}，"
                           f"可用等级：{', '.join(levels) or '未声明'}")
                except (ValueError, RuntimeError) as error:
                    notify(str(error), "error")
                continue
            if command == "/packages":
                if packages is None or not (packages.active or packages.disabled):
                    notify("当前没有配置资源包。")
                else:
                    for root in packages.active:
                        notify(f"已启用 {root}")
                    for root in packages.disabled:
                        notify(f"已禁用 {root}")
                continue
            if command.split(maxsplit=1)[0] == "/theme":
                options = command.split(maxsplit=1)
                if len(options) == 1:
                    notify(f"当前主题：{theme.name}，可选主题：{', '.join(available)}")
                elif options[1] not in available:
                    notify(f"未知主题 {options[1]}，输入 /theme 查看可选主题。", "error")
                else:
                    theme = available[options[1]]
                    if live:
                        live.select_theme(theme.name)
                    if ui:
                        ui.configure(session, theme, list(available))
                    if printer is not None:
                        printer.prefix = paint("assistant", "Agent：")
                    notify(f"当前主题：{theme.name}（仅本次会话）")
                continue
            if command == "/prompts":
                if not session.prompt_templates:
                    notify("当前没有可用的提示词模板。")
                for template in session.prompt_templates.values():
                    hint = f" {template.argument_hint}" if template.argument_hint else ""
                    notify(f"/{template.name}{hint}  {template.description}")
                continue
            if command == "/skills":
                if not session.skills:
                    notify("当前没有可用技能。")
                for skill in session.skills.values():
                    manual = "（手动）" if skill.disable_model_invocation or "read" not in session.tools else ""
                    notify(f"/skill:{skill.name} {manual}{skill.description}")
                continue
            if command == "/cancel":
                if running is None:
                    notify("当前没有正在执行的任务。")
                else:
                    discarded = len(compaction_queue or [])
                    running.cancel()
                    await asyncio.gather(running, return_exceptions=True)
                    running = None
                    notify("当前任务已取消。")
                    if discarded:
                        notify(f"已取消 {discarded} 条排队输入，未发送。")
                continue

            parts = command.split(maxsplit=1)
            tree_args = command.split(maxsplit=2)
            summarize_tree = tree_args[:2] == ["/tree", "--summary"]
            if summarize_tree or command in ("/new", "/tree", "/fork") or parts[0] in ("/model", "/compact"):
                if command == "/model":
                    notify(f"当前模型：{session.model_name or '未指定'}")
                elif running is not None:
                    notify("当前任务正在执行，请等待完成或先输入 /cancel。")
                elif parts[0] == "/compact":
                    try:
                        keep, focus = _parse_compact(command)
                        if command.split()[1:2] != ["--keep"]:
                            keep = getattr(session, "keep_recent_tokens", keep)
                    except ValueError as error:
                        notify(str(error))
                    else:
                        running = asyncio.create_task(compact(keep, focus))
                        await asyncio.sleep(0)
                elif summarize_tree or command in ("/tree", "/fork"):
                    tree_action = "/tree --summary" if summarize_tree else command
                    tree_focus = tree_args[2] if summarize_tree and len(tree_args) == 3 else None
                    tree_rows = build_tree_rows(session.get_tree(), session.leaf_id)
                    if not tree_rows:
                        notify("当前会话没有已保存的节点。")
                    else:
                        notify("复制到新会话（不含选中节点）" if tree_action == "/fork" else "会话树")
                        for _, line in tree_rows:
                            if ui:
                                ui.renderer.line(line)
                            else:
                                write_line(plain(line))
                elif command == "/new":
                    session.reset()
                    if ui:
                        ui.last_batch.clear()
                    notify("已开始新会话。")
                else:
                    try:
                        await session.switch_model(parts[1])
                    except (ValueError, RuntimeError, OSError) as error:
                        notify(f"错误：{error}")
                    else:
                        notify(f"已切换模型：{session.model_name}")
                continue

            if parts[0] in ("/follow", "/steer"):
                if len(parts) < 2:
                    notify(f"用法：{parts[0]} 消息内容")
                    continue
                text = parts[1]

            # 在入队前展开，避免无效技能中断已有任务或延后到下一轮才报错。
            if text.startswith("/skill:"):
                try:
                    text = expand_skill_command(text, session.skills)
                except (ValueError, OSError) as error:
                    notify(f"技能加载失败：{error}")
                    continue

            if running is not None and is_mcp_command(text):
                notify("MCP 命令需要在会话空闲时执行。")
                continue
            if running is not None and session.extensions and session.extensions.command_for(text):
                notify("扩展命令需要在会话空闲时执行。")
                continue
            if running is None:
                running = asyncio.create_task(submit(text))
                # 让提问先启动，立即完成的任务无需再与读行任务竞争。
                await asyncio.sleep(0)
            elif compaction_queue is not None:
                compaction_queue.append((text, parts[0] == "/follow"))
                notify("已排队，压缩结束后发送。")
            elif parts[0] == "/follow":
                session.follow_up(text)
                notify("已加入后续队列。")
            else:
                session.steer(text)
                notify("已加入引导队列。")
    finally:
        tasks = [task for task in (reading, running) if task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
