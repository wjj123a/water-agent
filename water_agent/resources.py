import sys
from dataclasses import dataclass
from html import escape
from pathlib import Path

from water_agent.image_attachments import build_image_block, detect_image_mime_type
from water_agent.prompt_templates import PromptTemplate, expand_prompt_template
from water_agent.skills import Skill, expand_skill_command


def expand_user_input(text: str, skills: dict[str, Skill], templates: dict[str, PromptTemplate]) -> str:
    """只解释原始输入的一条命令，模板生成的文本不再触发技能或其他命令。"""
    if text.startswith("/skill:"):
        return expand_skill_command(text, skills)
    return expand_prompt_template(text, templates)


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


@dataclass(frozen=True)
class FileContext:
    text: str
    names: list[str]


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
            try:
                image = build_image_block(data, mime_type)
            except ValueError as error:
                raise ValueError(f"无法处理图片附件 {path}，{error}") from error
            images.append(image)
            hint = ""
            if image["mime_type"] != mime_type:
                hint = f'[Image converted from {mime_type} to {image["mime_type"]}.]'
            parts.append(f'<file name="{filename}">{hint}</file>\n')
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
        raise ValueError("build_initial_prompt 仅返回文本，请使用 process_file_arguments 读取图片附件")
    return file_text + prompt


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
