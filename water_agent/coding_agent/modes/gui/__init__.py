"""Water Agent 的本地桌面窗口。页面通过进程内桥接调用单独的 asyncio 循环。"""

import asyncio
import secrets
from collections.abc import Callable
from pathlib import Path
from threading import Thread
from typing import Any

from water_agent.coding_agent.config.live_settings import LiveSettings, TrustRevoked
from water_agent.coding_agent.modes.gui.controller import Desktop
from water_agent.coding_agent.modes.gui.workspaces import Workspaces


def page(token: str = "") -> str:
    root = Path(__file__).parent / "static"
    html = (root / "index.html").read_text(encoding="utf-8")
    style = (root / "css/app.css").read_text(encoding="utf-8")
    html = html.replace("/* APP_STYLE */", style)
    root = root / "js"
    script = (root / "app.js").read_text(encoding="utf-8")
    for module in ("editor", "preferences", "models", "providers", "packages"):
        script = script.replace(f"/* {module} */", (root / f"{module}.js").read_text(encoding="utf-8"))
    return html.replace("/* APP_SCRIPT */", script).replace("__WINDOW_KEY__", token or secrets.token_hex(24))


class Bridge:
    """唯一公开给页面的方法是 request。令牌只随本次窗口的内存页面交付。"""

    def __init__(self, loop: asyncio.AbstractEventLoop, controller: Desktop, workspace: Callable[[Path], LiveSettings]):
        self._loop = loop
        self._hub = Workspaces(controller, workspace)
        self._lock = asyncio.Lock()
        self._key = secrets.token_hex(24)
        self._window: Any = None

    def request(self, key: str, data: dict) -> dict:
        if not isinstance(key, str) or key != self._key or not isinstance(data, dict):
            return {"error": "无效窗口请求"}
        try:
            result = asyncio.run_coroutine_threadsafe(self._dispatch(data), self._loop).result()
            return {"data": result}
        except TrustRevoked as error:
            return {"fatal": str(error)}
        except (ValueError, RuntimeError, OSError) as error:
            return {"error": str(error)}
        except Exception as error:
            return {"error": f"操作未完成（{type(error).__name__}）"}

    async def _dispatch(self, data: dict) -> dict:
        kind = data.get("type")
        hub = self._hub
        async with self._lock:
            if data.get("workspaceId", hub.active) != hub.active:
                raise RuntimeError("工作区已切换，请重新操作")
            if kind in ("pick", "workspace", "package_pick"):
                from webview import FileDialog

                folder = kind != "pick"
                if kind == "package_pick" and hub.current.busy:
                    raise RuntimeError("请先停止当前任务")
                paths = await asyncio.to_thread(
                    self._window.create_file_dialog, FileDialog.FOLDER if folder else FileDialog.OPEN,
                    directory=str(hub.current.live.cwd), allow_multiple=not folder,
                )
                if not paths:
                    return {"cancelled": True}
                if kind == "package_pick":
                    selection = hub.current.live.resources.package_selection
                    if not selection:
                        raise ValueError("当前工作区无法管理资源包")
                    selection.add(Path(paths[0]))
                    return await hub.current.command({"type": "package_list"})
                if not folder:
                    if hub.current.busy:
                        raise RuntimeError("请等待当前任务结束再添加附件")
                    return {"files": hub.current.attach([Path(p) for p in paths])}
                await hub.select(Path(paths[0]))
            elif kind in ("workspace_select", "workspace_edit", "workspace_remove", "preferences"):
                await hub.manage(data)
            elif kind == "workspace_status":
                return {"workspaces": hub.rows()}
            else:
                active = {gui.live.session.model_name or "" for gui in hub.opened.values()}
                result = await hub.current.command(data, active_models=active)
                if "busy" not in result:
                    return result
                return self._decorate(result)

            return self._decorate(await hub.current.state(full=True))

    def _decorate(self, result: dict) -> dict:
        return {**result, "workspaceId": self._hub.active, "workspaces": self._hub.rows(),
                "preferences": self._hub.preferences}

    async def _close(self) -> None:
        async with self._lock:
            await self._hub.close()


def run_gui(live: LiveSettings, directory: Path | None, workspace: Callable[[Path], LiveSettings], *,
            stream: bool = True) -> int:
    import webview

    loop = asyncio.new_event_loop()
    worker = Thread(target=loop.run_forever, name="water-agent-gui", daemon=True)
    worker.start()
    try:
        asyncio.run_coroutine_threadsafe(live.__aenter__(), loop).result()
        bridge = None
        try:
            bridge = Bridge(loop, Desktop(live, directory, stream=stream), workspace)
            webview.settings["ALLOW_FILE_URLS"] = False
            bridge._window = webview.create_window(
                "Water Agent", html=page(bridge._key), js_api=bridge, width=1200, height=800, min_size=(400, 520),
                text_select=True, background_color="#F3F6FA",
            )
            webview.start(private_mode=True)
        finally:
            close = bridge._close() if bridge is not None else live.__aexit__(None, None, None)
            asyncio.run_coroutine_threadsafe(close, loop).result()
    finally:
        loop.call_soon_threadsafe(loop.stop)
        worker.join()
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()
    return 0
