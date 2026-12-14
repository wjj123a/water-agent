"""显式加载的 Python 扩展与会话内注册表。"""

from water_agent.coding_agent.extensions.api import ExtensionAPI
from water_agent.coding_agent.extensions.loader import ExtensionSource, load_extensions

__all__ = ["ExtensionAPI", "ExtensionSource", "load_extensions"]
