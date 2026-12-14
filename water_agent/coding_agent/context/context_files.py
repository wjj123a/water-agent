import sys
from html import escape
from pathlib import Path

_CONTEXT_FILES = (
    "AGENTS.override.md",
    "AGENTS.md",
    "AGENTS.MD",
    "CLAUDE.md",
    "CLAUDE.MD",
)


def load_context_file(directory: str | Path) -> dict[str, str] | None:
    """按优先级返回指定目录中的第一份可读说明文件。"""
    folder = Path(directory).resolve()
    for name in _CONTEXT_FILES:
        path = folder / name
        try:
            if not path.is_file():
                continue
            with path.open(encoding="utf-8-sig", newline="") as file:
                content = file.read()
        except (OSError, UnicodeDecodeError) as error:
            print(f"无法读取上下文文件 {path}: {error}", file=sys.stderr)
            continue
        return {"path": str(path), "content": content}

    return None


def load_project_context_files(
    cwd: str | Path,
    user_dir: str | Path,
) -> list[dict[str, str]]:
    """依次收集用户目录、各级父目录和工作目录的说明。"""
    workspace = Path(cwd).resolve()
    directories = [Path(user_dir).resolve()]
    directories.extend(reversed(workspace.parents))
    directories.append(workspace)

    context_files = []
    seen = set()
    for directory in directories:
        if directory in seen:
            continue
        seen.add(directory)

        context_file = load_context_file(directory)
        if context_file is not None:
            context_files.append(context_file)

    return context_files


def render_project_context(context_files: list[dict[str, str]]) -> str:
    """按发现顺序将各份说明拼成系统提示词中的项目上下文段落。"""
    if not context_files:
        return ""

    sections = ["Project-specific instructions and guidelines:"]
    for context_file in context_files:
        path = escape(context_file["path"])
        content = context_file["content"]
        sections.append(
            f'<project_instructions path="{path}">\n{content}\n</project_instructions>'
        )

    body = "\n\n".join(sections)
    return f"<project_context>\n{body}\n</project_context>"
