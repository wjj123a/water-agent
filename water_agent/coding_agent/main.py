import asyncio
import os
import sys
from functools import partial
from pathlib import Path

from water_agent.ai.client import AGNES_CHAT_MODELS, AGNES_CN_BASE_URL, AGNES_TEST_MODEL
from water_agent.coding_agent.cli import build_parser, choose_trust
from water_agent.coding_agent.compaction import ContextBudget
from water_agent.coding_agent.config.live_settings import LiveSettings
from water_agent.coding_agent.config.settings import merge_settings
from water_agent.coding_agent.context.attachments import process_file_arguments
from water_agent.coding_agent.context.context_files import load_project_context_files
from water_agent.coding_agent.context.system_prompt import build_system_prompt, load_system_prompt_files
from water_agent.coding_agent.core.app import create_session, run_prompt
from water_agent.coding_agent.core.runtime import Resources
from water_agent.coding_agent.core.startup import SessionFiles, load_startup
from water_agent.coding_agent.mcp.config import load_mcp_config
from water_agent.coding_agent.modes.interactive import run_interactive
from water_agent.coding_agent.modes.json_mode import run_json_mode
from water_agent.coding_agent.modes.print_mode import run_print_mode
from water_agent.coding_agent.modes.rpc_mode import run_rpc_mode
from water_agent.coding_agent.modes.streaming import write_stdout
from water_agent.coding_agent.resources.loader import expand_user_input
from water_agent.coding_agent.resources.package_selection import PackageProfile, PackageSelection
from water_agent.coding_agent.resources.packages import discover_packages, package_specs
from water_agent.coding_agent.resources.prompt_templates import discover_prompt_templates
from water_agent.coding_agent.resources.skills import discover_skills
from water_agent.coding_agent.resources.themes import discover_themes, terminal_colors_enabled
from water_agent.coding_agent.session.store import SessionInfo, SessionStore


def select_session(sessions: list[SessionInfo]) -> SessionInfo | None:
    if not sessions:
        print("当前工作区没有可恢复的会话。", file=sys.stderr)
        return None

    print("当前工作区的历史会话（最近修改在前）", file=sys.stderr)
    for number, item in enumerate(sessions, start=1):
        timestamp = item.modified.astimezone().strftime("%Y-%m-%d %H:%M")
        short_id = item.session_id[:8]
        label = ""
        if item.is_fork:
            label = f"[副本 {short_id}] " if short_id.isalnum() else "[副本] "
        print(f"{number:>3}. {timestamp}  {label}{item.preview}", file=sys.stderr)

    while True:
        print("输入会话编号，回车或 q 取消 > ", end="", file=sys.stderr, flush=True)
        try:
            choice = input().strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return None
        if not choice or choice.lower() == "q":
            return None
        if choice.isdecimal() and len(choice) <= len(str(len(sessions))):
            number = int(choice)
            if 1 <= number <= len(sessions):
                return sessions[number - 1]
        print(f"请输入 1 到 {len(sessions)} 之间的编号。", file=sys.stderr)


async def start_interactive(live: LiveSettings, *, stream: bool, directory: Path | None, tui: bool) -> None:
    tty = sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    async with live:
        color = terminal_colors_enabled(tty)
        resources = live.resources
        interact = partial(run_interactive, live.session, write_chunk=write_stdout if stream else None,
                           packages=resources.packages, themes=resources.themes, theme_name=resources.theme,
                           color=color, live=live, directory=directory)
        if not tty:
            await interact()
            return

        from prompt_toolkit import PromptSession
        from prompt_toolkit.formatted_text import ANSI
        from prompt_toolkit.patch_stdout import patch_stdout

        with patch_stdout(raw=color):
            if tui:
                from water_agent.coding_agent.modes.tui import TerminalUI

                ui = TerminalUI(live.session, color=color)
                await interact(read_line=ui.read_line, ui=ui)
            else:
                terminal = PromptSession[str]()

                async def read_line(prompt: str) -> str:
                    return await terminal.prompt_async(ANSI(prompt) if color else prompt)

                await interact(read_line=read_line)


async def start_rpc(model_name: str, *, session_id: str, stream: bool, **session_options) -> int:
    async with create_session(model_name, **session_options) as session:
        return await run_rpc_mode(session, session_id=session_id, stream=stream)


def main(argv: list[str] | None = None, *, client_factory=None) -> int:
    parser = build_parser()
    args = parser.parse_intermixed_args(argv)
    if args.gui:
        if (args.interactive or args.no_tui or args.mode or args.print_mode or args.prompt is not None
                or args.attachments or args.resume):
            parser.error("--gui 独立运行，请在桌面窗口内选择历史会话、输入问题和添加附件")
        args.interactive = True
    context_budget = None
    if args.context_window is not None:
        try:
            context_budget = ContextBudget(
                args.context_window, args.reserve_tokens or 0,
                auto_compact=not args.no_auto_compact, keep_recent_tokens=args.keep_recent_tokens,
            )
        except ValueError as error:
            parser.error(str(error))
    elif args.reserve_tokens is not None:
        parser.error("--reserve-tokens 需配合 --context-window 使用")
    elif args.keep_recent_tokens is not None:
        parser.error("--keep-recent-tokens 需配合 --context-window 使用")
    if args.continue_recent and args.no_session:
        parser.error("--continue 不能与 --no-session 同时使用")

    if args.resume and args.no_session:
        parser.error("--resume 不能与 --no-session 同时使用")
    rpc = args.mode == "rpc"
    if rpc and (args.interactive or args.print_mode or args.resume or args.prompt is not None or args.attachments):
        parser.error("--mode rpc 从标准输入读取命令，不能同时使用 --interactive、--print、--resume、提示词或附件")
    explicit_print = args.print_mode or args.mode in ("text", "json")
    if explicit_print and args.interactive:
        parser.error("打印模式不能与 --interactive 同时使用")
    if explicit_print and args.prompt is None:
        if args.resume:
            parser.error("打印模式使用 --resume 时请提供 prompt，标准输入用于选择会话")
        if not sys.stdin.isatty():
            try:
                args.prompt = sys.stdin.read()
            except (OSError, ValueError) as error:
                parser.error(f"读取标准输入失败：{error}")
            if not args.prompt.strip():
                parser.error("打印模式需要非空 prompt 或管道输入")
    if args.resume and args.prompt is None:
        args.interactive = True

    if args.interactive:
        if args.prompt is not None or args.attachments:
            parser.error("--interactive 模式请在启动后输入问题，不能同时传入提示词或附件")
    elif not rpc and args.prompt is None:
        parser.error("请提供 prompt 提示词，或使用 --interactive")

    try:
        cwd = (args.cwd or Path.cwd()).resolve()
        file_args = []
        for attachment in args.attachments:
            if not attachment.startswith("@") or attachment == "@":
                parser.error(f"附件应使用 @文件路径，收到 {attachment!r}")

            file_args.append(attachment[1:])
        file_text, images = process_file_arguments(file_args, cwd=cwd)
        user_dir = Path.home() / ".water_agent"
        files = SessionFiles(cwd, user_dir, args.session_dir)
        selected = None
        if args.resume:
            selected = select_session(SessionStore.list_sessions(files.directory, cwd=cwd))
            if selected is None:
                return 0
        initial_store = files.restore(selected, args.continue_recent)
        interactive_tty = (args.interactive and not args.gui and sys.stdin.isatty() and sys.stdout.isatty()
                           and os.environ.get("TERM") != "dumb")
        trusted = choose_trust(cwd, user_dir, args.trust_override, interactive_tty)
        cli = {
            "model_options": {k: getattr(args, k) for k in (
                "temperature", "top_p", "max_output_tokens", "thinking", "thinking_budget"
            ) if getattr(args, k) is not None},
            "retry": {k: v for k, v in (("max_retries", args.max_retries), ("base_delay_ms", args.retry_delay_ms),
                                        ("max_delay_ms", args.max_retry_delay_ms)) if v is not None},
            "enabled_tools": args.enabled_tools,
            "theme": args.theme,
        }
        if client_factory is None:
            from openai import AsyncOpenAI

            client_factory = AsyncOpenAI

        def prepare(trusted: bool, overrides: dict, *, cwd: Path = cwd, files: SessionFiles = files,
                    initial_store: SessionStore | None = initial_store, original: bool = True,
                    package_profile: PackageProfile | None = None) -> Resources:
            startup = load_startup(cwd, user_dir, model=args.model, agnes=args.agnes, base_url=args.base_url,
                                   overrides=merge_settings(cli, {}, overrides), project_trusted=trusted)
            settings, models, model_inputs = startup.settings, startup.models, startup.inputs
            # 命令行指定的项目资源只属于启动目录，不在新工作区重新解析相对路径。
            mcp_servers = load_mcp_config(cwd / args.mcp_config.expanduser()) if original and args.mcp_config else None
            base, append = load_system_prompt_files(
                cwd, user_dir,
                project_trusted=trusted,
                system_prompt=args.system_prompt if original else None,
                append_system_prompt=args.append_system_prompt if original else None,
            )
            context_files = [] if args.no_context_files else load_project_context_files(cwd, user_dir)
            system_prompt = build_system_prompt(base, append, context_files)

            warnings: list[str] = []
            warn = warnings.append

            specs = settings.get("packages", []) + (package_specs(args.package or [], cwd) if original else [])
            selection = None
            if args.gui:
                selection = PackageSelection.prepare(user_dir, cwd, specs, args.no_packages, package_profile)
                specs = selection.specs()
            packages = discover_packages([] if args.no_packages else specs, warn)
            extensions = [*packages.extensions, *((args.extension or []) if original else [])]
            if args.gui and not settings.get("model_name"):
                saved = initial_store.model_name if initial_store else None
                if models:
                    settings["model_name"] = next(iter(models))
                elif not settings.get("base_url") and (not saved or "::" in saved or saved in AGNES_CHAT_MODELS):
                    # 仅保存连接不改变默认选择，新会话偏好由 GUI 在初始化时应用。
                    settings.update(model_name=AGNES_TEST_MODEL, base_url=AGNES_CN_BASE_URL)
                    for identity in AGNES_CHAT_MODELS:
                        model_inputs.setdefault(identity, ["text"])
            if args.gui and args.agnes and not args.model and models and AGNES_TEST_MODEL not in models:
                startup.settings["model_name"] = next(
                    (key for key, spec in models.items() if spec.provider == "agnes"), AGNES_TEST_MODEL)
            model_name = startup.select(initial_store, bool(extensions))
            themes = {}
            theme_name = settings.get("theme", "system")
            if args.interactive:
                theme_dirs = [user_dir / "themes"]
                if trusted:
                    theme_dirs.append(cwd / ".water_agent" / "themes")
                themes = discover_themes(theme_dirs + packages.themes, warn)
                if theme_name not in themes:
                    warn(f"未知主题 {theme_name}，使用 system")

            skills = {} if args.no_skills else discover_skills(
                cwd, user_dir=user_dir, project_trusted=trusted, paths=packages.skills, warn=warn,
            )
            prompt_templates = {} if args.no_prompt_templates else discover_prompt_templates(
                cwd, user_dir=user_dir, project_trusted=trusted,
                paths=[*((args.prompt_template or []) if original else []), *packages.prompts], warn=warn,
            )
            options = {
                "retry": settings.get("retry"),
                "model_options": settings.get("model_options"),
                "context_budget": context_budget,
                "auto_compact": not args.no_auto_compact,
                "models": models,
                "store_factory": None if args.no_session else files,
                "initial_store": initial_store,
                "client_factory": client_factory,
                "base_url": settings.get("base_url"),
                "cwd": cwd,
                "enabled_tools": settings.get("enabled_tools"),
                "system_prompt": system_prompt,
                "skills": skills,
                "prompt_templates": prompt_templates,
                "extensions": extensions or None,
                "mcp_servers": mcp_servers,
            }
            if args.gui:
                # 首次启动可以先进入设置添加连接。实际发送仍由凭据解析器校验。
                options["allow_login"] = True

            if args.model_input is not None:
                model_inputs[model_name] = args.model_input.split(",")
            return Resources(model_name, model_inputs, options, packages, themes, theme_name, warnings,
                             settings.get("compaction", {}), explicit_model=args.model is not None,
                             package_selection=selection)

        resources = prepare(trusted, {})
        for warning in resources.warnings:
            print(warning, file=sys.stderr)
        if resources.theme not in resources.themes:
            resources.theme = "system"
        model_name, model_inputs, session_options = resources.model_name, resources.inputs, resources.options
        models = session_options["models"]
        # 文本附件会在提问前插入文件块，先展开原始提示词中的命令。
        if file_text and args.prompt:
            args.prompt = expand_user_input(args.prompt, session_options["skills"], session_options["prompt_templates"])

    except (ValueError, OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1

    session_header = None
    if args.mode in ("json", "rpc"):
        session_header = initial_store.header if initial_store is not None else files.header

    stream = (args.interactive or args.mode in ("json", "rpc")) if args.stream is None else args.stream
    try:
        if rpc:
            assert session_header is not None
            return asyncio.run(start_rpc(
                model_name, session_id=session_header["id"], stream=stream, model_inputs=model_inputs, **session_options,
            ))
        if args.interactive:
            live = LiveSettings(cwd, user_dir, trusted, resources, prepare)
            if args.gui:
                from water_agent.coding_agent.modes.gui import run_gui

                def workspace(target: Path) -> LiveSettings:
                    local_files = SessionFiles(target, user_dir, args.session_dir)
                    allowed = choose_trust(target, user_dir, False if args.trust_override is False else None, False)
                    configure = partial(prepare, cwd=target, files=local_files, initial_store=None, original=False)
                    return LiveSettings(target, user_dir, allowed, configure(allowed, {}), configure)

                return run_gui(live, None if args.no_session else files.directory, workspace, stream=stream)
            asyncio.run(start_interactive(live, stream=stream, directory=None if args.no_session else files.directory,
                                          tui=not args.no_tui))
            return 0

        assert args.prompt is not None  # 单次模式已在参数解析后检查提示词
        model_input = model_inputs.get(model_name)
        if model_input is None and models is None:
            model_input = ["text"]
        submit = partial(
            run_prompt,
            file_text + args.prompt,
            model_name,
            images=images,
            model_input=model_input,
            stream_text=stream,
            **session_options,
        )
        if session_header is not None:
            return asyncio.run(run_json_mode(submit, session_header=session_header))
        return asyncio.run(run_print_mode(submit, stream=stream))
    except (RuntimeError, ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
