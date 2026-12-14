"""交互设置与资源的生命周期。项目配置不能决定对自己的信任。"""

import asyncio
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

from water_agent.agent_session import AgentSession
from water_agent.app import create_session
from water_agent.config import load_settings_file, load_trust_file, merge_settings, resolve_project_trust, validate_compaction
from water_agent.packages import PackageResources
from water_agent.providers.options import ModelOptions
from water_agent.themes import Theme
from water_agent.tui.render import clean


class TrustRevoked(RuntimeError):
    """信任已撤销，无法创建安全的替代会话时退出交互循环。"""


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    temp = Path(file.name)
    try:
        with file:
            json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _trust_data(path: Path, cwd: Path, enabled: bool) -> dict:
    # Windows 路径大小写不同也应只保留一个决定。
    decisions = {k: v for k, v in load_trust_file(path).items() if Path(k) != cwd}
    return {**decisions, str(cwd): enabled}


def choose_trust(cwd: Path, user_dir: Path, override: bool | None, interactive: bool) -> bool:
    path = user_dir / "trust.json"
    decisions = load_trust_file(path)
    known = {Path(key) for key, value in decisions.items() if value is not None}
    if override is not None or not interactive or known.intersection((cwd, *cwd.parents)):
        return resolve_project_trust(cwd, decisions, override=override)
    try:
        choice = input(f"信任 {clean(str(cwd))} 并加载项目设置、资源包和扩展代码？"
                       " [1] 仅本次  [2] 始终信任  [回车] 跳过 > ").strip()
    except (EOFError, KeyboardInterrupt):
        return False
    if choice == "2":
        _save(path, _trust_data(path, cwd, True))
    return choice in ("1", "2")


@dataclass
class Resources:
    model_name: str
    inputs: dict[str, list[str]]
    options: dict
    packages: PackageResources
    themes: dict[str, Theme]
    theme: str
    warnings: list[str]
    compaction: dict = field(default_factory=dict)
    explicit_model: bool = False


class SessionOwner:
    """每套资源在独立任务内成对打开和关闭，避免交错退出 MCP 的取消作用域。"""

    def __init__(self) -> None:
        self.stop = asyncio.Event()
        self.task: asyncio.Task | None = None

    async def open(self, resources: Resources, previous: AgentSession | None = None) -> AgentSession:
        ready = asyncio.get_running_loop().create_future()
        options = dict(resources.options, model_inputs=resources.inputs)
        options.setdefault("allow_login", sys.stdin.isatty() and sys.stdout.isatty())
        name = resources.model_name
        if previous:
            name = previous.model_name or name
            options.update(initial_store=None, needs_images=previous.requires_images)

        async def own() -> None:
            try:
                async with create_session(name, **options) as session:
                    session.configure_compaction(resources.compaction)
                    if previous:
                        session.inherit_history(previous)
                    ready.set_result(session)
                    await self.stop.wait()
            except BaseException as exc:
                if not ready.done():
                    ready.set_exception(exc)
                else:
                    raise

        self.task = asyncio.create_task(own())
        try:
            return await ready
        except BaseException:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            raise

    async def close(self) -> None:
        self.stop.set()
        if self.task:
            await self.task


class LiveSettings:
    def __init__(self, cwd: Path, user_dir: Path, trusted: bool, resources: Resources,
                 prepare: Callable[[bool, dict], Resources]):
        self.cwd, self.user_dir, self.trusted = cwd, user_dir, trusted
        self.resources = resources
        self.prepare = prepare
        self.overrides: dict = {}
        self.owner = SessionOwner()
        self.session: AgentSession

    async def __aenter__(self) -> "LiveSettings":
        self.session = await self.owner.open(self.resources)
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.owner.close()

    def select_theme(self, name: str) -> None:
        self.resources.theme = name
        self.overrides["theme"] = name

    def save_compaction(self, scope: str, enabled: bool, keep: int, reserve: int) -> None:
        path = self.user_dir / "settings.json"
        data = load_settings_file(path)
        policy = data.setdefault("compaction", {})
        values = {"keepRecentTokens": keep, "reserveTokens": reserve}
        spec = self.session.model_spec
        key = f"{spec.provider}/{spec.model_id}" if spec else self.session.model_name
        if scope == "reset":
            policy.get("modelOverrides", {}).pop(key, None)
        elif scope in ("model", "global"):
            policy["enabled"] = enabled
            if scope == "global":
                policy.update(values)
            else:
                policy.setdefault("modelOverrides", {})[key] = values
        else:
            raise ValueError("请选择有效的压缩配置范围")
        validate_compaction(policy)
        project = load_settings_file(self.cwd / ".water_agent/settings.json") if self.trusted else {}
        effective = merge_settings(data, project, {}, project_trusted=self.trusted)["compaction"]
        previous = self.session.compaction_options
        self.session.configure_compaction(effective)
        try:
            _save(path, data)
        except OSError:
            self.session.configure_compaction(previous)
            raise
        self.resources.compaction = effective

    async def apply(self, command: str) -> str:
        action, *args = command.split()
        trusted, overrides = self.trusted, self.overrides.copy()
        destination = None
        data: dict = {}
        message = "已重新加载设置和资源。"
        if action == "/trust":
            path = self.user_dir / "trust.json"
            if not args:
                saved = resolve_project_trust(self.cwd, load_trust_file(path))
                return (f"当前工作区 {self.cwd}，本次{'已' if trusted else '未'}信任，"
                        f"持久配置{'已' if saved else '未'}信任。/trust once | always | off | revoke")
            if len(args) != 1 or args[0] not in ("once", "always", "off", "revoke"):
                raise ValueError("用法：/trust once | always | off | revoke")
            trusted = args[0] in ("once", "always")
            if args[0] in ("always", "revoke"):
                destination, data = path, _trust_data(path, self.cwd, trusted)
            message = ("已信任" if trusted else "已停用") + "项目资源" + ("（已保存）" if destination else "（仅本次）")
        elif action == "/settings":
            if not args:
                opts = self.session.model_options
                return (f"theme={self.resources.theme}  temperature={opts.temperature}  top_p={opts.top_p}  "
                        f"max_output_tokens={opts.max_output_tokens}\n/settings 选项 值 [--save]，默认仅本次生效。")
            save = args[-1] == "--save"
            if save:
                args.pop()
            if len(args) != 2 or args[0] not in ("theme", "temperature", "top_p", "max_output_tokens"):
                raise ValueError("用法：/settings theme|temperature|top_p|max_output_tokens 值 [--save]")
            key, value = args
            change: dict
            if key == "theme":
                change = {"theme": value}
            else:
                options = {key: int(value) if key == "max_output_tokens" else float(value)}
                ModelOptions().merge(options)
                change = {"model_options": options}
            overrides = merge_settings(overrides, {}, change)
            if save:
                destination = self.user_dir / "settings.json"
                data = merge_settings(load_settings_file(destination), {}, change)
            message = f"{key}={value}" + ("（已保存到用户设置）" if save else "（仅本次）")
        elif command != "/reload":
            raise ValueError("用法：/reload")

        revoke = action == "/trust" and args == ["revoke"]
        if revoke and destination:
            # 即使项目是唯一的模型来源，也必须允许用户撤销继承的信任。
            _save(destination, data)
            destination = None
        owner = SessionOwner()
        try:
            candidate = self.prepare(trusted, overrides)
            if action == "/trust" and not trusted and candidate.theme not in candidate.themes:
                overrides.pop("theme", None)
                candidate = self.prepare(trusted, overrides)
            if candidate.warnings:
                raise ValueError("\n".join(candidate.warnings))
            session = await owner.open(candidate, self.session)
        except Exception as error:
            if revoke:
                raise TrustRevoked(f"已撤销工作区信任，无法在禁用项目资源后继续，将结束交互。{error}") from error
            raise
        try:
            if destination:
                _save(destination, data)
        except BaseException:
            await owner.close()
            raise
        old = self.owner
        self.owner, self.session, self.resources = owner, session, candidate
        self.trusted, self.overrides = trusted, overrides
        try:
            await old.close()
        except Exception as error:
            message += f" 旧资源关闭异常（{type(error).__name__}）。"
        return message
