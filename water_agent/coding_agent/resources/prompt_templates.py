"""从 Markdown 文件发现提示词模板，按命令名进行单次文本替换。"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from water_agent.coding_agent.mcp.context import MCP_COMMANDS
from water_agent.coding_agent.resources.frontmatter import read_frontmatter


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    description: str
    content: str
    path: Path
    argument_hint: str | None = None


INTERACTIVE_COMMANDS = {"exit", "cancel", "new", "tree", "fork", "model", "compact", "follow", "steer",
                        "skills", "prompts", "packages", "theme", "login", "logout", "usage", "thinking",
                        "trust", "settings", "reload", "sessions", "name", "tags", "stats", "models",
                        "copy", "expand", "help"}
_PLACEHOLDER = re.compile(
    r"\$\{(?P<target>[0-9]+|ARGUMENTS|@):-(?P<default>[^}]*)\}"
    r"|\$\{@:(?P<start>[0-9]+)(?::(?P<length>[0-9]+))?\}"
    r"|\$(?P<simple>ARGUMENTS|@|[0-9]+)"
)


def parse_command_args(text: str) -> list[str]:
    """仅参数开头的引号开始分组。保留空参数和路径中的反斜杠。"""
    args = []
    index = 0
    while index < len(text):
        if text[index].isspace():
            index += 1
            continue
        value = ""
        if text[index] in ("'", '"'):
            quote = text[index]
            start = index
            index += 1
            chars = []
            while index < len(text) and text[index] != quote:
                if text[index] == "\\" and text[index + 1:index + 2] == quote:
                    index += 1
                chars.append(text[index])
                index += 1
            if index < len(text):
                value = "".join(chars)
                index += 1
            else:
                # 未闭合的引号视作普通字符，后面的参数仍按空白拆分。
                index = start
        start = index
        while index < len(text) and not text[index].isspace():
            index += 1
        args.append(value + text[start:index])
    return args


def substitute_args(content: str, args: list[str]) -> str:
    """只在模板原文上扫描一次，参数和默认值中的占位符不再解释。"""
    all_args = " ".join(args)

    def replace(match: re.Match[str]) -> str:
        if match["start"] is not None:
            start = max(0, int(match["start"]) - 1)
            end = start + int(match["length"]) if match["length"] is not None else None
            return " ".join(args[start:end])
        target = match["target"] or match["simple"]
        if target in ("@", "ARGUMENTS"):
            value = all_args
        else:
            position = int(target)
            value = args[position - 1] if 1 <= position <= len(args) else ""
        return value or match["default"] or ""

    return _PLACEHOLDER.sub(replace, content)


def is_reserved_command(name: str) -> bool:
    return name in INTERACTIVE_COMMANDS or name in MCP_COMMANDS or name.startswith("skill:")


def expand_prompt_template(text: str, templates: dict[str, PromptTemplate]) -> str:
    if not text.startswith("/") or not templates:
        return text
    command, *rest = text.split(maxsplit=1)
    name = command[1:]
    if is_reserved_command(name) or name not in templates:
        return text
    return substitute_args(templates[name].content, parse_command_args(rest[0] if rest else ""))


def _load_template(path: Path) -> PromptTemplate:
    name = path.stem
    if is_reserved_command(name) or any(char.isspace() for char in name):
        raise ValueError("文件名与内置命令冲突或含空白")
    with path.open("rb") as file:
        header = read_frontmatter(file)
        body = file.read().decode("utf-8-sig").replace("\r\n", "\n").strip("\n")
    if not body.strip():
        raise ValueError("模板正文为空")
    description = header.get("description", "")
    hint = header.get("argument-hint")
    if not isinstance(description, str) or (hint is not None and not isinstance(hint, str)):
        raise ValueError("description 和 argument-hint 必须为文本")
    if not description.strip():
        first = next(line.strip() for line in body.splitlines() if line.strip())
        description = first[:60] + ("..." if len(first) > 60 else "")
    return PromptTemplate(name, description.strip(), body, path, hint)


def discover_prompt_templates(
    cwd: str | Path, *, user_dir: str | Path | None = None, project_trusted: bool = False,
    paths: list[str | Path] | None = None, warn: Callable[[str], None] | None = None,
) -> dict[str, PromptTemplate]:
    """按用户、可信项目、显式路径的顺序发现模板。目录只扫描当前层。"""
    workspace = Path(cwd).expanduser().resolve()
    user = Path(user_dir).expanduser().absolute() if user_dir is not None else Path.home() / ".water_agent"
    roots = [user / "prompts"]
    if project_trusted:
        roots.append(workspace / ".water_agent" / "prompts")
    explicit = [workspace / Path(item).expanduser() for item in paths or []]
    report = warn if warn is not None else lambda message: None
    templates: dict[str, PromptTemplate] = {}
    for root in dict.fromkeys([*roots, *explicit]):
        try:
            if root.is_symlink() or root.is_junction() or root.parent.is_symlink() or root.parent.is_junction():
                continue
            if root.is_dir():
                files = sorted(root.glob("*.md"))
            elif root in explicit and root.is_file() and root.suffix == ".md":
                files = [root]
            else:
                if root in explicit:
                    report(f"找不到模板目录或 Markdown 文件 {root}")
                continue
        except OSError as error:
            report(f"无法扫描模板路径 {root}，{error}")
            continue
        for path in files:
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                template = _load_template(path)
            except (OSError, ValueError) as error:
                report(f"跳过提示词模板 {path}，{error}")
                continue
            previous = templates.get(template.name)
            if previous is None:
                templates[template.name] = template
            elif previous.path != path:
                report(f"模板 {template.name} 重名，保留 {previous.path}，跳过 {path}")
    return templates
