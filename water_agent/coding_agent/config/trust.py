from pathlib import Path

from .storage import load_json_object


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
    decisions = load_json_object(path)

    for name, decision in decisions.items():
        if not Path(name).is_absolute():
            raise ValueError(f"{path} 中的 {name!r} 必须是绝对路径")

        if decision is not None and not isinstance(decision, bool):
            raise ValueError(f"{path} 中的 {name!r} 只能是布尔值或 null")

    return decisions


def trust_data(path: Path, cwd: Path, enabled: bool) -> dict:
    # Windows 路径大小写不同也应只保留一个决定。
    decisions = {k: v for k, v in load_trust_file(path).items() if Path(k) != cwd}
    return {**decisions, str(cwd): enabled}
