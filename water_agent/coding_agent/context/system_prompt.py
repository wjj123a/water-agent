from pathlib import Path

from .context_files import render_project_context


def _read_prompt_file(path: Path) -> str:
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            return file.read()
    except UnicodeDecodeError as error:
        raise ValueError(f"系统提示词文件不是有效的 UTF-8 文本 {path}") from error


def load_system_prompt_files(
    cwd: str | Path,
    user_dir: str | Path,
    *,
    project_trusted: bool = False,
    system_prompt: str | None = None,
    append_system_prompt: list[str] | None = None,
) -> tuple[str | None, str | None]:
    """基础和追加说明各自按命令行、可信项目、用户目录的顺序选择来源。"""
    workspace = Path(cwd)

    def discover(name: str) -> str | None:
        if project_trusted is True:
            project_file = workspace / ".water_agent" / name
            if project_file.is_file():
                return _read_prompt_file(project_file)
        user_file = Path(user_dir) / name
        return _read_prompt_file(user_file) if user_file.is_file() else None

    def resolve_input(value: str) -> str:
        path = workspace / value
        try:
            is_file = path.is_file()
        except OSError:
            # 长文本等合法提示词可能超过系统的路径长度限制。
            return value
        return _read_prompt_file(path) if is_file else value

    base = discover("SYSTEM.md") if system_prompt is None else resolve_input(system_prompt)
    if append_system_prompt is None:
        append = discover("APPEND_SYSTEM.md")
    else:
        append = "\n\n".join(resolve_input(value) for value in append_system_prompt if value)
    return base, append


def build_system_prompt(
    base: str | None,
    append: str | None,
    context_files: list[dict[str, str]],
) -> str:
    """将非空的基础说明、追加说明和目录说明合成一条系统消息。"""
    addendum = f"<addendum>\n{append}\n</addendum>" if append else ""
    sections = (base, addendum, render_project_context(context_files))
    return "\n\n".join(section for section in sections if section)
