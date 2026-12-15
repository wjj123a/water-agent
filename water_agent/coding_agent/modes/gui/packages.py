"""资源包详情。预览仅读取静态信息，已加载的能力按当前会话实际来源归属。"""

import json
from pathlib import Path

from ...config.live_settings import LiveSettings
from ...resources.package_selection import PackageSelection

GROUPS = ("tools", "commands", "skills", "prompts", "themes", "providers", "hooks")
PREFIX = {"commands": "/", "skills": "/skill:", "prompts": "/"}


def metadata(root: Path) -> dict:
    file = root / "water-package.json"
    try:
        if file.is_symlink() or not file.is_file() or file.stat().st_size > 64 * 1024:
            return {}
        value = json.loads(file.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def label(meta: dict, key: str, fallback: str = "") -> str:
    value = meta.get(key)
    return value.strip()[:400] if isinstance(value, str) and value.strip() else fallback


def active_names(live: LiveSettings) -> list[str]:
    packs = getattr(live.resources, "packages", None)
    return [label(metadata(root), "name", root.name) for root in packs.active] if packs else []


def detail(live: LiveSettings, selection: PackageSelection, root: Path) -> dict:
    session, resources = live.session, live.resources
    active = root in resources.packages.active
    available = root.is_dir() and root.resolve() == root
    meta = metadata(root) if available else {}
    extensions = root / "extensions"
    features: dict[tuple[str, str], dict] = {}

    def add(kind: str, name: str, description: str = "", enabled: bool = True) -> None:
        hints = meta.get(kind)
        if not description and isinstance(hints, dict):
            description = label(hints, name)
        features[kind, name] = {"kind": kind, "name": PREFIX.get(kind, "") + name,
                                "description": description, "enabled": active and enabled}

    if active:
        api = session.extensions
        if api:
            for (kind, name), source in api.origins.items():
                if source.parent != extensions or source not in resources.packages.extensions:
                    continue
                if kind == "tools":
                    add(kind, name, api.tools[name][0].get("description", ""), name in session.tools)
                else:
                    add(kind, name)
            for event, source in api.hook_sources.values():
                if source.parent == extensions and source in resources.packages.extensions:
                    add("hooks", event)
        for name, skill in session.skills.items():
            if skill.path.is_relative_to(root / "skills"):
                add("skills", name, skill.description)
        for name, prompt in session.prompt_templates.items():
            if prompt.path.parent == root / "prompts":
                add("prompts", name, prompt.description)
        for name, theme in resources.themes.items():
            if theme.path and theme.path.parent == root / "themes":
                add("themes", name, "终端配色主题")
    elif available:
        for kind in GROUPS:
            hints = meta.get(kind)
            if isinstance(hints, dict):
                for name in hints:
                    add(kind, name)
        for kind, pattern in (("skills", "*/SKILL.md"), ("prompts", "*.md"), ("themes", "*.json"),
                              ("extensions", "*.py")):
            directory = root / kind
            if directory.is_symlink() or directory.is_junction() or not directory.is_dir():
                continue
            for file in sorted(directory.glob(pattern)):
                if file.name.startswith(("_", ".")) or file.is_symlink() or not file.is_file():
                    continue
                name = file.parent.name if kind == "skills" else file.name if kind == "extensions" else file.stem
                if kind == "themes" and meta.get("themes"):
                    continue
                add(kind, name)

    local = root in selection.profile.local
    origin = "配置" if root in selection.configured else "本地" if local else "示例"
    return {"path": str(root), "name": label(meta, "name", root.name), "description": label(meta, "description"),
            "active": active, "source": origin, "available": available, "removable": local and not active,
            "features": list(features.values())}


def catalog(live: LiveSettings) -> dict:
    selection = live.resources.package_selection
    if not selection or selection.locked:
        return {"locked": True, "items": [], "selected": [], "defaults": []}
    roots = selection.catalog
    selected = selection.profile.selected
    return {"locked": False, "warning": live.package_warning, "items": [detail(live, selection, p) for p in roots],
            "selected": None if selected is None else [str(p) for p in selected if p in roots],
            "defaults": list(map(str, selection.defaults))}
