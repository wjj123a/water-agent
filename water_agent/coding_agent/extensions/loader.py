"""在应用上下文内加载调用方明确指定的可信 Python 代码。"""

import inspect
import runpy
from collections.abc import Callable
from pathlib import Path

from water_agent.coding_agent.extensions.api import ExtensionAPI

ExtensionSource = str | Path | Callable[[ExtensionAPI], None]


def load_extensions(api: ExtensionAPI, sources: list[ExtensionSource]) -> None:
    seen: set[Path] = set()
    for source in sources:
        register: object
        if callable(source):
            register = source
            label = getattr(source, "__name__", "register")
        else:
            path = (api.cwd / Path(source).expanduser()).resolve()
            if path in seen:
                continue
            if path.suffix != ".py" or not path.is_file():
                raise ValueError(f"扩展必须是已有的 Python 文件 {path}")
            seen.add(path)
            label = str(path)
            try:
                register = runpy.run_path(str(path)).get("register")
            except Exception as error:
                raise ValueError(f"无法加载扩展 {path}，{error}") from error
        if not callable(register) or inspect.iscoroutinefunction(register):
            raise ValueError(f"扩展 {label} 需要同步入口 register(api)")
        previous = api.source
        try:
            api.source = None if callable(source) else path
            register(api)
        except Exception as error:
            raise ValueError(f"扩展 {label} 注册失败，{error}") from error
        finally:
            api.source = previous
