"""@ 只发现工作区文件，选定的引用在发送时重新校验、按预算展开。"""

import os
from collections import deque
from html import escape
from pathlib import Path, PurePosixPath

from water_agent.coding_agent.context.attachments import build_image_block, detect_image_mime_type

SKIP = {"node_modules", "__pycache__", "dist", "build", "target", "venv", "env", "coverage"}
MAX_ENTRIES = 30_000
TEXT_LIMIT = 64 * 1024


def allowed(name: str) -> bool:
    return (name.isprintable() and not name.startswith(".") and name.casefold() not in SKIP
            and not name.casefold().endswith((".key", ".pem", ".pfx", ".p12", ".pyc"))
            and ":" not in name and "\\" not in name and not name.endswith((" ", ".")))


def checked(cwd: Path, relative: str) -> Path:
    parts = PurePosixPath(relative).parts
    if not parts or PurePosixPath(relative).is_absolute() or relative != "/".join(parts):
        raise ValueError("请选择当前工作区中的相对路径")
    path = cwd
    for part in parts:
        path = path / part
        if not allowed(part) or path.is_symlink() or path.is_junction():
            raise ValueError("该路径不能用于 @ 引用")
    if not path.resolve(strict=True).is_relative_to(cwd) or not (path.is_dir() or path.is_file()):
        raise ValueError("该引用已不在当前工作区")
    return path


def search(cwd: Path, query: str) -> list[dict]:
    terms = query.casefold().replace("\\", "/").split()
    pending = deque([cwd])
    matches = []
    seen = 0
    while pending and seen < MAX_ENTRIES:
        base = pending.popleft()
        if base != cwd and (base.is_symlink() or base.is_junction() or not base.resolve().is_relative_to(cwd)):
            continue
        try:
            with os.scandir(base) as entries:
                for item in entries:
                    seen += 1
                    if seen > MAX_ENTRIES:
                        break
                    if not allowed(item.name) or item.is_symlink() or item.is_junction():
                        continue
                    folder = item.is_dir(follow_symlinks=False)
                    if folder:
                        pending.append(Path(item.path))
                    elif not item.is_file(follow_symlinks=False):
                        continue
                    path = Path(item.path).relative_to(cwd).as_posix()
                    if not all(t in path.casefold() for t in terms):
                        continue
                    name = item.name.casefold()
                    rank = (0 if terms and name == terms[0] else 1 if name.startswith(terms[0] if terms else "") else 2)
                    matches.append((rank, path.count("/"), not folder, path.casefold(), path))
        except OSError:
            continue
    return [{"path": path, "folder": not file} for _, _, file, _, path in sorted(matches)[:40]]


def expand(cwd: Path, references: list[str]) -> tuple[str, list[dict[str, str]]]:
    parts, images = [], []
    for relative in references:
        folder = relative.endswith("/")
        path = checked(cwd, relative.rstrip("/"))
        if path.is_dir() != folder:
            raise ValueError(f"引用类型已变化，请重新选择 {relative}")
        if folder:
            entries = []
            for child in path.iterdir():
                if not allowed(child.name) or child.is_symlink() or child.is_junction():
                    continue
                entries.append((not child.is_dir(), child.name))
                if len(entries) > 500:
                    break
            text = "\n".join(name + ("" if file else "/") for file, name in sorted(entries)[:200])
            if len(entries) > 200:
                text += "\n[目录仅列出 200 项]"
        else:
            with path.open("rb") as source:
                data = source.read(TEXT_LIMIT + 1)
                if mime := detect_image_mime_type(data):
                    data += source.read(10 * 1024 * 1024 + 1 - len(data))
                    if len(data) > 10 * 1024 * 1024:
                        raise ValueError("图片超过 10 MiB")
                    images.append(build_image_block(data, mime))
                    text = f"[图片 {mime}]"
                else:
                    try:
                        text = data[:TEXT_LIMIT].decode("utf-8-sig")
                    except UnicodeDecodeError:
                        text = data[:TEXT_LIMIT].decode("utf-8", errors="replace")
                    if "\x00" in text or "\ufffd" in text[:-1]:
                        text = f"[二进制文件 {path.stat().st_size} 字节]"
                    elif len(data) > TEXT_LIMIT or len(text.splitlines()) > 2000:
                        text = "\n".join(text.splitlines()[:2000]) + "\n[文件已截断]"
        parts.append(f'<file name="{escape(relative)}">\n{text}\n</file>\n')
    return "".join(parts), images
