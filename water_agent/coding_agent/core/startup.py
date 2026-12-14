"""CLI 和 SDK 共享的会话路径、恢复与模型选择。资源启用策略由各入口决定。"""

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from water_agent.ai.client import AGNES_CHAT_MODELS, AGNES_CN_BASE_URL, AGNES_TEST_MODEL
from water_agent.ai.models import ModelSpec, parse_models
from water_agent.coding_agent.config.settings import load_settings
from water_agent.coding_agent.models.clients import known_provider
from water_agent.coding_agent.session.store import SessionInfo, SessionStore, session_directory


class SessionFiles:
    """预分配 ID，首次有消息时才创建文件。"""

    def __init__(self, cwd: Path, user_dir: Path, directory: str | Path | None):
        self.cwd = cwd
        self.directory = session_directory(cwd, user_dir, directory)
        self.renew()

    def renew(self) -> None:
        self.header = SessionStore.new_header(self.cwd)

    def __call__(self) -> SessionStore:
        path = self.directory / f"{uuid4().hex}.jsonl"
        return SessionStore.create(path, cwd=self.cwd, header=self.header)

    def restore(self, resume: SessionInfo | str | Path | None, recent: bool) -> SessionStore | None:
        if resume is not None and recent:
            raise ValueError("resume 和 continue_recent 不能同时使用")
        if isinstance(resume, SessionInfo):
            return SessionStore.open_selected(resume, cwd=self.cwd)
        if resume is not None:
            return SessionStore.open_for_workspace(self.cwd / Path(resume).expanduser(), cwd=self.cwd)
        if recent:
            return SessionStore.open_recent(self.directory, cwd=self.cwd)
        return None


@dataclass
class Startup:
    settings: dict
    models: dict[str, ModelSpec] | None
    inputs: dict[str, list[str]]
    explicit_model: str | None

    def select(self, initial: SessionStore | None, extensions: bool = False) -> str:
        name = self.settings.get("model_name")
        if name and self.models is None:
            self.inputs.setdefault(name, ["text"])
        if initial and self.explicit_model is None and initial.model_name:
            saved = initial.model_name
            qualified = "::" in saved and (known_provider(saved.partition("::")[0]) or extensions)
            if self.models is not None:
                known = saved in self.models
            else:
                known = not self.inputs or saved in self.inputs or qualified
            if not known:
                raise ValueError(f"历史模型 {saved} 不在当前候选列表，请用 --model 显式指定模型")
            name = saved
        if not name or not name.strip():
            raise ValueError("请通过 --model 或 settings.json 中的 model_name 指定模型")
        return name


def load_startup(
    cwd: Path, user_dir: Path, *, model: str | None, agnes: bool, base_url: str | None,
    overrides: dict | None = None, project_trusted: bool = False, sdk: bool = False,
    models: dict[str, ModelSpec] | None = None, model_inputs: dict[str, list[str]] | None = None,
) -> Startup:
    if agnes and base_url is not None:
        raise ValueError("agnes 和 base_url 不能同时指定")
    layer = {**(overrides or {}), "model_name": AGNES_TEST_MODEL if agnes and model is None else model,
             "base_url": AGNES_CN_BASE_URL if agnes else base_url}
    settings = load_settings(cwd, layer, project_trusted=project_trusted and not sdk, user_dir=user_dir)
    catalog = parse_models(models if models is not None else settings.get("models"))
    # 保持低层 SDK 显式选择模型、未使用用户目录时的端点隔离。
    if sdk and model is not None and (models is not None or catalog is None) and not agnes and base_url is None:
        settings.pop("base_url", None)
    inputs = dict(model_inputs if model_inputs is not None else (settings.get("model_inputs") or {}))
    if not sdk and catalog is None and settings.get("base_url", "").rstrip("/") == AGNES_CN_BASE_URL:
        for name in AGNES_CHAT_MODELS:
            inputs.setdefault(name, ["text"])
    return Startup(settings, catalog, inputs, model)
