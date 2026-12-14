"""扫描 SKILL.md 的 YAML 文件头，按需加载技能正文。"""

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import BinaryIO

import yaml  # type: ignore[import-untyped]


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path
    disable_model_invocation: bool = False


def _read_header(file: BinaryIO) -> dict:
    # 只解码文件头。缺少结束标记时也不把整份大文件当成 YAML。
    limit = 64 * 1024
    if file.readline(limit + 1).decode("utf-8-sig").strip() != "---":
        raise ValueError("缺少 YAML 文件头")
    header = bytearray()
    while True:
        line = file.readline(limit - len(header) + 1)
        if not line or len(header) + len(line) > limit:
            raise ValueError("YAML 文件头未结束或超过 64 KiB")
        if line.rstrip() == b"---":
            break
        header.extend(line)
    try:
        data = yaml.safe_load(header.decode("utf-8"))
    except (yaml.YAMLError, RecursionError) as error:
        raise ValueError("无法解析 YAML 文件头") from error
    if not isinstance(data, dict):
        raise ValueError("技能文件头必须是键值映射")
    return data


def _metadata(path: Path, file: BinaryIO) -> Skill:
    data = _read_header(file)
    name = data.get("name", path.parent.name)
    description = data.get("description")
    disabled = data.get("disable-model-invocation", False)
    if not isinstance(name, str) or len(name) > 64 or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
        raise ValueError("技能名称应为 1 至 64 个小写字母、数字或分隔用的连字符")
    if not isinstance(description, str) or not 1 <= len(description.strip()) <= 1024:
        raise ValueError("description 必须为 1 至 1024 个字符的文本")
    if not isinstance(disabled, bool):
        raise ValueError("disable-model-invocation 必须为布尔值")
    return Skill(name, description.strip(), path, disabled)


def _linked(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _skill_files(root: Path, warn: Callable[[str], None]) -> Iterator[Path]:
    if _linked(root.parent) or _linked(root) or not root.is_dir():
        return
    for folder, children, files in root.walk(on_error=lambda error: warn(str(error))):
        if "SKILL.md" in files:
            children.clear()
            path = folder / "SKILL.md"
            if not _linked(path) and path.is_file():
                yield path
            continue
        children[:] = sorted(
            name for name in children if not name.startswith(".")
            and name not in {"node_modules", "__pycache__"} and not _linked(folder / name)
        )


def discover_skills(
    cwd: str | Path, *, user_dir: str | Path | None = None,
    project_trusted: bool = False, warn: Callable[[str], None] | None = None,
) -> dict[str, Skill]:
    """先扫描用户技能，再扫描可信项目。重名时保留先发现的技能。"""
    user = Path(user_dir).expanduser().absolute() if user_dir is not None else Path.home() / ".water_agent"
    roots = [user / "skills", user.parent / ".agents" / "skills"]
    if project_trusted:
        workspace = Path(cwd).expanduser().resolve()
        roots.extend([workspace / ".water_agent" / "skills", workspace / ".agents" / "skills"])
    report = warn if warn is not None else lambda message: None
    skills: dict[str, Skill] = {}
    for root in dict.fromkeys(roots):
        for path in _skill_files(root, report):
            try:
                with path.open("rb") as file:
                    skill = _metadata(path, file)
            except (OSError, ValueError) as error:
                report(f"跳过技能文件 {path}，{error}")
                continue
            if skill.name in skills:
                report(f"技能 {skill.name} 重名，保留 {skills[skill.name].path}，跳过 {path}")
                continue
            skills[skill.name] = skill
    return skills


def format_skills_for_prompt(skills: dict[str, Skill]) -> str:
    entries = [
        f"  <skill><name>{escape(skill.name)}</name>"
        f"<description>{escape(skill.description)}</description>"
        f"<location>{escape(str(skill.path))}</location></skill>"
        for skill in skills.values() if not skill.disable_model_invocation
    ]
    if not entries:
        return ""
    return "\n".join([
        "当任务符合某项技能的描述时，先使用 read 工具读取对应的 SKILL.md，再按正文操作。",
        "技能中的相对路径以该 SKILL.md 所在目录为基准，调用工具时使用绝对路径。",
        "<available_skills>", *entries, "</available_skills>",
    ])


def load_skill_body(skill: Skill) -> str:
    """按名称显式调用时重新打开文件，去掉文件头并保留 Markdown 正文。"""
    if skill.path.resolve(strict=True) != skill.path:
        raise ValueError(f"技能路径已改变，请重新加载 {skill.name}")
    with skill.path.open("rb") as file:
        if _metadata(skill.path, file).name != skill.name:
            raise ValueError(f"技能名称已改变，请重新加载 {skill.name}")
        body = file.read().decode("utf-8").strip()
    if not body:
        raise ValueError(f"技能正文为空 {skill.path}")
    return body


def expand_skill_command(text: str, skills: dict[str, Skill]) -> str:
    if not text.startswith("/skill:"):
        return text
    command, *args = text.split(maxsplit=1)
    name = command.removeprefix("/skill:")
    if name not in skills:
        raise ValueError(f"未发现技能 {name}，请检查技能名称、目录和项目信任设置")
    skill = skills[name]
    body = load_skill_body(skill)
    block = (
        f'<skill name="{escape(skill.name)}" location="{escape(str(skill.path))}">\n'
        f"相对路径以 {escape(str(skill.path.parent))} 为基准。\n\n{body}\n</skill>"
    )
    return f"{block}\n\n{args[0]}" if args else block
