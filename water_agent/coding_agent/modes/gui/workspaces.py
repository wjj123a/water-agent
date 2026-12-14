"""窗口的工作区列表与本机偏好。仅在选中时才加载目录里的资源。"""

import asyncio
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

from water_agent.coding_agent.config.live_settings import LiveSettings
from water_agent.coding_agent.config.storage import save_json
from water_agent.coding_agent.modes.gui.controller import Desktop

DEFAULTS = {"fontSize": 15, "sendKey": "enter", "reduceTransparency": False,
            "reduceMotion": False, "expandTools": False}


@dataclass(frozen=True)
class Place:
    id: str
    path: str
    alias: str = ""
    pinned: bool = False


def preferences(changes: dict) -> dict:
    if not isinstance(changes, dict):
        raise ValueError("无效的偏好设置")
    for key, value in changes.items():
        if key not in DEFAULTS or type(value) is not type(DEFAULTS[key]):
            raise ValueError("无效的偏好设置")
        if key == "fontSize" and (not isinstance(value, int) or not 13 <= value <= 20):
            raise ValueError("字号应在 13 到 20 之间")
        if key == "sendKey" and value not in ("enter", "ctrl"):
            raise ValueError("无效的发送快捷键")
    return {**DEFAULTS, **changes}


class Workspaces:
    def __init__(self, desktop: Desktop, factory: Callable[[Path], LiveSettings]):
        self.factory = factory
        user_dir = getattr(desktop.live, "user_dir", None)
        self.path = user_dir / "gui.json" if user_dir else None
        self.places: dict[str, Place] = {}
        self.preferences = DEFAULTS.copy()
        self.stream = desktop.stream_text
        if self.path and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.preferences = preferences(data.get("preferences", {}))
                for item in data.get("workspaces", []):
                    entry = Place(**item)
                    if (not isinstance(entry.id, str) or not entry.id or not Path(entry.path).is_absolute()
                            or not isinstance(entry.alias, str) or type(entry.pinned) is not bool):
                        raise ValueError("无效工作区")
                    self.places[entry.id] = entry
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"请检查桌面设置 {self.path}，文件格式错误") from exc
        cwd = getattr(desktop.live, "cwd", None) or desktop.live.session.cwd
        initial = self._find(cwd)
        if initial is None:
            initial = Place(uuid4().hex, str(cwd))
            self.places[initial.id] = initial
            if desktop.directory is not None:
                self._save(self.places, self.preferences)
        self.active = initial.id
        self.opened = {self.active: desktop}

    def _find(self, path: Path) -> Place | None:
        return next((p for p in self.places.values() if Path(p.path) == path), None)

    def _save(self, places: dict[str, Place], prefs: dict) -> None:
        if self.path:
            save_json(self.path, {"workspaces": [asdict(p) for p in places.values()], "preferences": prefs})
        self.places, self.preferences = places, prefs

    @property
    def current(self) -> Desktop:
        return self.opened[self.active]

    def rows(self) -> list[dict]:
        result = []
        for place in sorted(self.places.values(), key=lambda p: not p.pinned):
            gui = self.opened.get(place.id)
            result.append({**asdict(place), "name": place.alias or Path(place.path).name or place.path,
                           "opened": bool(gui), "busy": bool(gui and gui.busy),
                           "session": gui.live.session.session_name if gui else None})
        return result

    def lookup(self, key: str) -> Place:
        if not isinstance(key, str) or key not in self.places:
            raise ValueError("请选择已添加的工作区")
        return self.places[key]

    async def select(self, path: Path) -> Desktop:
        path = path.resolve(strict=True)
        if not path.is_dir():
            raise ValueError("工作区目录不可用")
        entry = self._find(path) or Place(uuid4().hex, str(path))
        if entry.id not in self.opened:
            live = self.factory(path)
            await live.__aenter__()
            try:
                files = live.resources.options["store_factory"]
                gui = Desktop(live, files.directory if files else None, stream=self.stream)
                if entry.id not in self.places:
                    self._save({**self.places, entry.id: entry}, self.preferences)
                self.opened[entry.id] = gui
            except BaseException:
                await live.__aexit__(None, None, None)
                raise
        self.active = entry.id
        return self.current

    async def manage(self, data: dict) -> None:
        kind = data["type"]
        if kind == "preferences":
            changes = data.get("changes")
            if not isinstance(changes, dict):
                raise ValueError("无效的偏好设置")
            self._save(self.places, preferences({**self.preferences, **changes}))
            return
        entry = self.lookup(data["id"])
        if kind == "workspace_select":
            if Path(entry.path).resolve(strict=True) != Path(entry.path):
                raise ValueError("工作区位置已变化，请重新添加")
            await self.select(Path(entry.path))
        elif kind == "workspace_edit":
            alias, pinned = data.get("alias", entry.alias), data.get("pinned", entry.pinned)
            if not isinstance(alias, str) or len(alias) > 64 or not alias.isprintable() or type(pinned) is not bool:
                raise ValueError("工作区别名最多 64 个可打印字符")
            self._save({**self.places, entry.id: replace(entry, alias=alias.strip(), pinned=pinned)}, self.preferences)
        elif kind == "workspace_remove":
            gui = self.opened.get(entry.id)
            if gui and gui.busy:
                raise RuntimeError("该工作区还有任务在运行")
            if entry.id == self.active:
                raise RuntimeError("请先切换到其他工作区，再从列表中移除")
            self._save({k: v for k, v in self.places.items() if k != entry.id}, self.preferences)
            if gui:
                self.opened.pop(entry.id)
                await self._release(gui)

    @staticmethod
    async def _release(gui: Desktop) -> None:
        try:
            await gui.close()
        finally:
            await gui.live.__aexit__(None, None, None)

    async def close(self) -> None:
        results = await asyncio.gather(*(self._release(gui) for gui in self.opened.values()), return_exceptions=True)
        self.opened.clear()
        for result in results:
            if isinstance(result, BaseException):
                raise result
