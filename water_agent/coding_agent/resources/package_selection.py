"""桌面端按工作区选择本地包。配置和发现只提供候选，浏览时不加载扩展。"""

import hashlib
import json
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from ..config.storage import save_json
from .packages import PackageSpec

KINDS = ("extensions", "prompts", "skills", "themes")


def is_package(root: Path) -> bool:
    for kind in KINDS:
        folder = root / kind
        if folder.is_dir() and not folder.is_symlink() and not folder.is_junction():
            return True
    return False


def bundled_packages() -> list[Path]:
    if getattr(sys, "frozen", False):
        library = Path(__file__).resolve().parents[3] / "bundled-packs"
        return list(sorted(library.iterdir())) if library.is_dir() else []
    repo = Path(__file__).resolve().parents[3]
    if not (repo / "pyproject.toml").is_file():
        return []
    return [repo / "packages/ecommerce", repo / "examples/package_demo/study"]


def profile_path(user_dir: Path, cwd: Path) -> Path:
    key = hashlib.sha256(os.path.normcase(str(cwd.resolve())).encode()).hexdigest()
    return user_dir / "gui-packages" / f"{key}.json"


def paths(values: object) -> tuple[Path, ...]:
    if not isinstance(values, list) or not all(isinstance(v, str) and Path(v).is_absolute() for v in values):
        raise ValueError("无效的资源包路径列表")
    return tuple(dict.fromkeys(Path(v) for v in values))


@dataclass(frozen=True)
class PackageProfile:
    local: tuple[Path, ...] = ()
    selected: tuple[Path, ...] | None = None

    def data(self) -> dict:
        return {"local": list(map(str, self.local)),
                "selected": None if self.selected is None else list(map(str, self.selected))}

    @classmethod
    def load(cls, path: Path) -> "PackageProfile":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        if not isinstance(data, dict) or set(data) != {"local", "selected"}:
            raise ValueError("资源包偏好格式错误")
        return cls(paths(data["local"]), None if data["selected"] is None else paths(data["selected"]))


@dataclass
class PackageSelection:
    file: Path
    profile: PackageProfile
    configured: dict[Path, bool]
    bundled: tuple[Path, ...]
    locked: bool

    @classmethod
    def prepare(cls, user_dir: Path, cwd: Path, specs: list[PackageSpec], locked: bool,
                profile: PackageProfile | None = None) -> "PackageSelection":
        file = profile_path(user_dir, cwd)
        if locked:
            return cls(file, PackageProfile(), {}, (), True)
        supplied = profile or PackageProfile.load(file)
        bundled = tuple(p for p in bundled_packages() if is_package(p) and p.resolve() == p)
        return cls(file, supplied, {s.path: s.enabled for s in specs}, bundled, False)

    @property
    def catalog(self) -> list[Path]:
        # 已选项目目录不构成新的授权，撤销信任时不再来自 configured。
        return list(dict.fromkeys([*self.configured, *self.bundled, *self.profile.local]))

    @property
    def defaults(self) -> list[Path]:
        return [p for p, enabled in self.configured.items() if enabled]

    def specs(self) -> list[PackageSpec]:
        if self.profile.selected is None:
            return [PackageSpec(p, enabled) for p, enabled in self.configured.items()]
        return [PackageSpec(p) for p in self.profile.selected
                if p in self.catalog and p.resolve() == p and p.is_dir()]

    def check_editable(self) -> None:
        if self.locked:
            raise ValueError("启动时使用了 --no-packages，本次不能加载资源包")

    def add(self, root: Path) -> None:
        self.check_editable()
        root = root.resolve(strict=True)
        if not is_package(root):
            raise ValueError("请选择含有 extensions、skills、prompts 或 themes 的资源包根目录")
        if root in self.catalog:
            raise ValueError("此目录已在资源包列表中")
        self._save(replace(self.profile, local=(*self.profile.local, root)))

    def forget(self, root: Path, active: list[Path]) -> None:
        self.check_editable()
        if root not in self.profile.local or root in active:
            raise ValueError("只能移除未加载的手动添加目录，请先停用该包")
        local = tuple(p for p in self.profile.local if p != root)
        selected = self.profile.selected
        if selected is not None:
            selected = tuple(p for p in selected if p != root)
        self._save(PackageProfile(local, selected))

    def _save(self, profile: PackageProfile) -> None:
        save_json(self.file, profile.data())
        self.profile = profile

    def choose(self, selected: object, confirmed: object, active: list[Path]) -> PackageProfile:
        self.check_editable()
        choice = None if selected is None else paths(selected)
        for root in self.defaults if choice is None else choice:
            if root not in self.catalog or root.resolve() != root or not root.is_dir():
                raise ValueError("目录不可用或未在此工作区登记，请重新选择")
            if root not in active and confirmed is not True:
                raise ValueError("请先确认信任准备启用的资源包")
        return replace(self.profile, selected=choice)
