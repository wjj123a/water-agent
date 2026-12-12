import sys
from html import escape
from pathlib import Path

from image_attachments import build_image_block, detect_image_mime_type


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


def process_file_arguments(
    file_args: list[str],
    *,
    cwd: str | Path,
) -> tuple[str, list[dict[str, str]]]:
    """按参数顺序收集文件标签和图片块，图片的正文不写入标签。"""
    parts = []
    images = []
    for name in file_args:
        path = (Path(cwd) / Path(name).expanduser()).resolve()
        if not path.is_file():
            raise ValueError(f"附件不存在或不是普通文件 {path}")

        data = path.read_bytes()
        if not data:
            continue

        filename = escape(path.as_posix())
        mime_type = detect_image_mime_type(data)
        if mime_type is not None:
            images.append(build_image_block(data, mime_type))
            parts.append(f'<file name="{filename}"></file>\n')
            continue

        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(f"附件不是有效的 UTF-8 文本 {path}") from error

        if content:
            parts.append(f'<file name="{filename}">\n{content}\n</file>\n')

    return "".join(parts), images


def build_initial_prompt(prompt: str, file_args: list[str], *, cwd: str | Path) -> str:
    """按参数顺序把文本附件放在用户问题之前。"""
    file_text, images = process_file_arguments(file_args, cwd=cwd)
    if images:
        raise ValueError("当前命令行尚不支持发送图片附件")
    return file_text + prompt
