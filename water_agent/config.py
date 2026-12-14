import copy
import json
from pathlib import Path

from water_agent.packages import package_specs
from water_agent.providers.model_registry import normalize_model_input, parse_models
from water_agent.model_requests import RetryPolicy
from water_agent.providers.options import ModelOptions


def merge_settings(
    user: dict,
    project: dict,
    cli: dict,
    *,
    project_trusted: bool = False,
) -> dict:
    # 1. 创建空字典
    merged: dict = {}

    # 2. 根据信任状态确定参与合并的配置
    layers: tuple[dict, ...]
    if project_trusted is True:
        layers = (user, project, cli)
    else:
        layers = (user, cli)

    # 3. 按优先级依次遍历配置
    for layer in layers:
        for key, value in layer.items():
            # 4. 跳过值为 None 的字段
            if key == "compaction" and isinstance(value, dict):
                prior = merged.get(key, {})
                models = dict(prior.get("modelOverrides", {}))
                for name, tokens in value.get("modelOverrides", {}).items():
                    models[name] = {**models.get(name, {}), **tokens}
                merged[key] = {**prior, **value, "modelOverrides": models}
            elif key in ("model_options", "retry") and isinstance(value, dict):
                merged[key] = {**(merged.get(key) or {}), **value}
            elif key == "packages" and value is not None:
                merged[key] = [*merged.get(key, []), *value]
            elif value is not None:
                merged[key] = value

    # 5. 返回合并结果的深拷贝
    return copy.deepcopy(merged)


def validate_compaction(options: dict) -> None:
    if not isinstance(options, dict) or type(options.get("enabled", True)) is not bool:
        raise ValueError("compaction 应为对象，enabled 应为布尔值")
    models = options.get("modelOverrides", {})
    if not isinstance(models, dict) or any(not name or not isinstance(v, dict) for name, v in models.items()):
        raise ValueError("compaction.modelOverrides 应按模型提供配置对象")
    for section in (options, *models.values()):
        for key, minimum in (("keepRecentTokens", 1), ("reserveTokens", 0)):
            value = section.get(key, minimum)
            if type(value) is not int or not minimum <= value <= 2**53 - 1:
                raise ValueError(f"{key} 应为不小于 {minimum} 的安全整数")


def load_settings_file(path: Path) -> dict:
    settings = _load_json_object(path)

    for key in ("model_name", "base_url", "theme"):
        value = settings.get(key)

        if value is not None and not isinstance(value, str):
            raise ValueError(f"{path} 中的 {key} 必须是字符串")

    tools = settings.get("enabled_tools")

    if tools is not None and (
        not isinstance(tools, list)
        or not all(isinstance(name, str) for name in tools)
    ):
        raise ValueError(f"{path} 中的 enabled_tools 必须是字符串列表")

    try:
        validate_compaction(settings.get("compaction", {}))
        parse_models(settings.get("models"))
        ModelOptions().merge(settings.get("model_options"))
        RetryPolicy.parse(settings.get("retry"))
    except ValueError as error:
        raise ValueError(f"{path} 中的 {error}") from error

    model_inputs = settings.get("model_inputs")
    if model_inputs is not None:
        if not isinstance(model_inputs, dict):
            raise ValueError(f"{path} 中的 model_inputs 必须是以模型名为键的对象")
        for name, modalities in model_inputs.items():
            if not name.strip():
                raise ValueError(f"{path} 中的 model_inputs 模型名不能为空")
            try:
                normalize_model_input(modalities)
            except ValueError as error:
                raise ValueError(f"{path} 中的 model_inputs[{name!r}] 无效，{error}") from error

    return settings


def load_settings(
    cwd: str | Path,
    cli: dict,
    *,
    project_trusted: bool = False,
    user_dir: str | Path | None = None,
) -> dict:
    # 1. 确定用户配置目录
    if user_dir is None:
        user_dir = Path.home() / ".water_agent"
    else:
        user_dir = Path(user_dir)

    # 2. 确定项目工作目录
    workspace = Path(cwd)

    # 3. 加载用户配置
    user = load_settings_file(
        user_dir / "settings.json"
    )

    # 4. 根据信任状态加载项目配置
    project = {}

    if project_trusted is True:
        project = load_settings_file(
            workspace / ".water_agent" / "settings.json"
        )

    for layer, base in ((user, user_dir), (project, workspace / ".water_agent")):
        if "packages" in layer:
            layer["packages"] = package_specs(layer["packages"], base)

    # 5. 合并配置
    return merge_settings(
        user,
        project,
        cli,
        project_trusted=project_trusted,
    )


def resolve_project_trust(
    cwd: str | Path,
    decisions: dict[str, bool | None],
    *,
    override: bool | None = None,
) -> bool:
    """优先采用本次选择，其次采用当前目录或最近父目录的信任决定。"""
    if override is not None:
        if not isinstance(override, bool):
            raise ValueError("override 必须是布尔值或 None")
        return override

    by_path = {}
    for name, decision in decisions.items():
        path = Path(name)
        if not path.is_absolute():
            raise ValueError(f"信任记录必须使用绝对路径 {name}")
        if decision is not None and not isinstance(decision, bool):
            raise ValueError(f"{path} 的信任决定必须是布尔值或 None")
        by_path[path] = decision

    workspace = Path(cwd).resolve()
    for directory in (workspace, *workspace.parents):
        decision = by_path.get(directory)
        if decision is not None:
            return decision
    return False


def load_trust_file(path: Path) -> dict[str, bool | None]:
    decisions = _load_json_object(path)

    for name, decision in decisions.items():
        if not Path(name).is_absolute():
            raise ValueError(f"{path} 中的 {name!r} 必须是绝对路径")

        if decision is not None and not isinstance(decision, bool):
            raise ValueError(f"{path} 中的 {name!r} 只能是布尔值或 null")

    return decisions


def _load_json_object(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path} 格式错误: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"{path} 的顶层必须是 JSON 对象")

    return data
