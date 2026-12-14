"""解析本地资源包声明，把已启用的目录交给现有资源加载器。"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PackageSpec:
    path: Path
    enabled: bool = True


@dataclass
class PackageResources:
    active: list[Path] = field(default_factory=list)
    disabled: list[Path] = field(default_factory=list)
    skills: list[Path] = field(default_factory=list)
    prompts: list[Path] = field(default_factory=list)
    extensions: list[Path] = field(default_factory=list)
    themes: list[Path] = field(default_factory=list)


def package_specs(entries: object, base: Path) -> list[PackageSpec]:
    """相对声明所在的 settings.json 解析路径，合并后仍保留各自来源。"""
    if not isinstance(entries, list):
        raise ValueError("packages 必须为本地资源包列表")
    specs = []
    for index, entry in enumerate(entries):
        if isinstance(entry, str):
            entry = {"source": entry}
        if not isinstance(entry, dict) or entry.keys() - {"source", "enabled"}:
            raise ValueError(f"packages[{index}] 只支持本地路径或包含 source、enabled 的对象")
        source = entry.get("source")
        enabled = entry.get("enabled", True)
        if not isinstance(source, str) or not source.strip() or not isinstance(enabled, bool):
            raise ValueError(f"packages[{index}] 需要非空 source 和布尔值 enabled")
        if "://" in source or source.startswith(("git:", "npm:")):
            raise ValueError(f"packages[{index}] 目前只支持本地目录")
        specs.append(PackageSpec((base / Path(source).expanduser()).resolve(), enabled))
    return specs


def discover_packages(specs: list[PackageSpec], warn: Callable[[str], None]) -> PackageResources:
    # 先合并再扫描，确保被项目禁用的用户包不会注册资源。
    result = PackageResources()
    for root, enabled in {item.path: item.enabled for item in specs}.items():
        if not enabled:
            result.disabled.append(root)
            continue
        if not root.is_dir():
            warn(f"跳过不存在的资源包目录 {root}")
            continue
        result.active.append(root)
        for kind, targets in (("skills", result.skills), ("prompts", result.prompts), ("themes", result.themes)):
            directory = root / kind
            if directory.is_dir() and not directory.is_symlink() and not directory.is_junction():
                targets.append(directory)
        directory = root / "extensions"
        if directory.is_dir() and not directory.is_symlink() and not directory.is_junction():
            result.extensions.extend(
                path for path in sorted(directory.glob("*.py"))
                if not path.name.startswith(("_", ".")) and not path.is_symlink() and path.is_file()
            )
    return result
