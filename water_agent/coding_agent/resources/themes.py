"""终端主题只为交互界面的标签和状态着色。"""

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Theme:
    name: str
    colors: dict[str, str]
    path: Path | None = field(default=None, compare=False)

    def paint(self, role: str, text: str) -> str:
        color = self.colors.get(role)
        if not color or not text:
            return text
        red, green, blue = (int(color[i:i+2], 16) for i in (1, 3, 5))
        return f"\x1b[38;2;{red};{green};{blue}m{text}\x1b[0m"


SYSTEM = Theme("system", {})
_DARK = Theme("dark", {
    "user": "#C4B5FD", "assistant": "#67E8F9", "tool": "#FDE68A",
    "success": "#86EFAC", "error": "#FCA5A5", "notice": "#CBD5E1",
})
_LIGHT = Theme("light", {
    "user": "#6D28D9", "assistant": "#0369A1", "tool": "#92400E",
    "success": "#166534", "error": "#B91C1C", "notice": "#475569",
})


def terminal_colors_enabled(is_terminal: bool) -> bool:
    return is_terminal and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"


def _read_theme(path: Path) -> Theme:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("name"), str):
        raise ValueError("需要主题名 name")
    name, colors = data["name"], data.get("colors")
    if not re.fullmatch(r"[\w.-]+", name):
        raise ValueError("主题名只允许文字、数字、点、下划线和连字符")
    if not isinstance(colors, dict) or not colors:
        raise ValueError("colors 需要至少一个颜色")
    for role, color in colors.items():
        if role not in _DARK.colors or not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError(f"无效颜色 {role}，请使用支持的角色和 #RRGGBB")
    return Theme(name, colors, path)


def discover_themes(directories: list[Path], warn: Callable[[str], None]) -> dict[str, Theme]:
    themes = {theme.name: theme for theme in (SYSTEM, _DARK, _LIGHT)}
    for root in dict.fromkeys(directories):
        if (root.is_symlink() or root.is_junction() or root.parent.is_symlink()
                or root.parent.is_junction() or not root.is_dir()):
            continue
        for path in sorted(root.glob("*.json")):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                theme = _read_theme(path)
            except (OSError, ValueError) as error:
                warn(f"跳过主题 {path}，{error}")
                continue
            if theme.name in themes:
                warn(f"主题 {theme.name} 重名，跳过 {path}")
                continue
            themes[theme.name] = theme
    return themes
