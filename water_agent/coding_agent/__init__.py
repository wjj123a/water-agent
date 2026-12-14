"""编码助手 SDK 与应用入口。"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from water_agent.coding_agent.sdk import Agent as Agent
    from water_agent.coding_agent.sdk import create_agent as create_agent

_EXPORTS = {
    "Agent": "water_agent.coding_agent.sdk",
    "create_agent": "water_agent.coding_agent.sdk",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    """只在使用具体能力时加载其依赖，导入低层包不启动应用。"""
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
