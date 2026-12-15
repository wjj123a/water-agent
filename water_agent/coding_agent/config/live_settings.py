"""应用设置的热更新，GUI 与终端共享。"""

from collections.abc import Callable
from pathlib import Path

from water_agent.ai.options import ModelOptions

from ..core.runtime import Resources, SessionOwner
from ..resources.package_selection import PackageProfile
from ..session.session import AgentSession
from .settings import load_settings_file, merge_settings, validate_compaction
from .storage import save_json
from .trust import load_trust_file, resolve_project_trust, trust_data


class TrustRevoked(RuntimeError):
    """信任已撤销，无法创建安全的替代会话时退出交互循环。"""


class LiveSettings:
    def __init__(self, cwd: Path, user_dir: Path, trusted: bool, resources: Resources,
                 prepare: Callable[..., Resources]):
        self.cwd, self.user_dir, self.trusted = cwd, user_dir, trusted
        self.resources = resources
        self.prepare = prepare
        self.overrides: dict = {}
        self.package_warning = ""
        self.owner = SessionOwner()
        self.session: AgentSession

    async def __aenter__(self) -> "LiveSettings":
        try:
            self.session = await self.owner.open(self.resources)
        except (ValueError, RuntimeError, OSError):
            # 手动启用的外部扩展可能在应用关闭期间被替换或损坏。
            # 暂时停用后再打开，用户仍然可以进入管理中心修复选择。
            selection = self.resources.package_selection
            if not selection or not selection.profile.selected or not self.resources.packages.active:
                raise
            fallback = PackageProfile(selection.profile.local, ())
            self.resources = self.prepare(self.trusted, {}, package_profile=fallback)
            self.owner = SessionOwner()
            self.session = await self.owner.open(self.resources)
            self.package_warning = "上次选择的资源包未能载入，已临时停用。请重新选择或应用当前设置。"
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
            save_json(path, data)
        except OSError:
            self.session.configure_compaction(previous)
            raise
        self.resources.compaction = effective

    async def apply(self, command: str, *, package_profile: PackageProfile | None = None) -> str:
        action, *args = command.split()
        trusted, overrides = self.trusted, self.overrides.copy()
        destination = None
        data: dict = {}
        message = "已重新加载设置和资源。"
        if package_profile is not None:
            selection = self.resources.package_selection
            if command != "/reload" or not selection or selection.locked:
                raise ValueError("当前会话无法切换资源包")
            destination = selection.file
            data = package_profile.data()
            message = "已更新当前工作区的资源包"
        elif action == "/trust":
            path = self.user_dir / "trust.json"
            if not args:
                saved = resolve_project_trust(self.cwd, load_trust_file(path))
                return (f"当前工作区 {self.cwd}，本次{'已' if trusted else '未'}信任，"
                        f"持久配置{'已' if saved else '未'}信任。/trust once | always | off | revoke")
            if len(args) != 1 or args[0] not in ("once", "always", "off", "revoke"):
                raise ValueError("用法：/trust once | always | off | revoke")
            trusted = args[0] in ("once", "always")
            if args[0] in ("always", "revoke"):
                destination, data = path, trust_data(path, self.cwd, trusted)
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
            save_json(destination, data)
            destination = None
        owner = SessionOwner()
        try:
            if package_profile is not None:
                candidate = self.prepare(trusted, overrides, package_profile=package_profile)
                if package_profile.selected is not None and candidate.packages.active != list(package_profile.selected):
                    raise ValueError("资源包目录或配置已变化，请重新加载后再选择")
                if candidate.theme not in candidate.themes and candidate.theme in self.resources.themes:
                    overrides["theme"] = "system"
                    candidate = self.prepare(trusted, overrides, package_profile=package_profile)
            else:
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
                save_json(destination, data)
        except BaseException:
            await owner.close()
            raise
        old = self.owner
        self.owner, self.session, self.resources = owner, session, candidate
        self.package_warning = ""
        self.trusted, self.overrides = trusted, overrides
        try:
            await old.close()
        except Exception as error:
            message += f" 旧资源关闭异常（{type(error).__name__}）。"
        return message
