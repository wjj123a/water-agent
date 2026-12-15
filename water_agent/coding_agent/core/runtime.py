"""每个工作区的运行资源与会话所有权。"""

import asyncio
import sys
from dataclasses import dataclass, field

from ..resources.package_selection import PackageSelection
from ..resources.packages import PackageResources
from ..resources.themes import Theme
from ..session.session import AgentSession
from .app import create_session


@dataclass
class Resources:
    model_name: str
    inputs: dict[str, list[str]]
    options: dict
    packages: PackageResources
    themes: dict[str, Theme]
    theme: str
    warnings: list[str]
    compaction: dict = field(default_factory=dict)
    explicit_model: bool = False
    package_selection: PackageSelection | None = None


class SessionOwner:
    """每套资源在独立任务内成对打开和关闭，避免交错退出 MCP 的取消作用域。"""

    def __init__(self) -> None:
        self.stop = asyncio.Event()
        self.task: asyncio.Task | None = None

    async def open(self, resources: Resources, previous: AgentSession | None = None) -> AgentSession:
        ready = asyncio.get_running_loop().create_future()
        options = dict(resources.options, model_inputs=resources.inputs)
        if "allow_login" not in options:
            options["allow_login"] = all(stream is not None and stream.isatty() for stream in (sys.stdin, sys.stdout))
        name = resources.model_name
        if previous:
            name = previous.model_name or name
            options.update(initial_store=None, needs_images=previous.requires_images)

        async def own() -> None:
            try:
                async with create_session(name, **options) as session:
                    session.configure_compaction(resources.compaction)
                    if previous:
                        session.inherit_history(previous)
                    ready.set_result(session)
                    await self.stop.wait()
            except BaseException as exc:
                if not ready.done():
                    ready.set_exception(exc)
                else:
                    raise

        self.task = asyncio.create_task(own())
        try:
            return await ready
        except BaseException:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            raise

    async def close(self) -> None:
        self.stop.set()
        if self.task:
            await self.task
