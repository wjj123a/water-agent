"""只读会话快照导出。HTML 不执行脚本，JSONL 用于原工作区恢复。"""

import json
import os
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from water_agent.coding_agent.session.session import AgentSession

WARNING = "导出可能包含敏感对话、文件内容和工具参数。JSONL 还包含其他分支，请妥善保管。"


def _block(block: dict) -> str:
    if block["type"] == "text":
        return block["text"]
    if block["type"] == "image":
        return f"[图片 {block.get('mime_type', '')}]"
    return block["name"] + " " + json.dumps(block["arguments"], ensure_ascii=False, indent=2)


def render_html(session: "AgentSession") -> bytes:
    title = escape(session.session_name or "Water Agent 会话")
    roles = {"user": "用户", "assistant": "助手", "tool_result": "工具结果"}
    sections = []
    for message in session.messages:
        role = message["role"]
        if role not in roles:
            continue
        label = roles[role]
        if role == "tool_result":
            label += " · " + message["tool_name"]
        body = "\n".join(_block(block) for block in message["content"])
        sections.append(f'<article class="{role}"><h2>{escape(label)}</h2><pre>{escape(body)}</pre></article>')
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{title}</title>
<style>
body{{margin:0 auto;padding:3rem 5%;max-width:56rem;font:16px/1.7 system-ui;color:#152e40;background:#f6f8fb}}
header{{border-bottom:2px solid #185a67;padding-bottom:1rem}} small{{color:#486177}}
h1,h2,pre{{margin:.4rem 0;overflow-wrap:anywhere}} h2{{font-size:.9rem;color:#136452}}
article{{padding:1rem 1.5rem;margin:1rem 0;background:white;border-radius:12px}}
.user{{background:#e6f1ff}} .user h2{{color:#154c87}} pre{{font:inherit;white-space:pre-wrap}}
.tool_result pre{{font:14px/1.6 monospace}} .tool_result{{border-left:4px solid #94a7b5}}
</style></head><body><header><small>Water Agent · 当前分支</small>
<h1>{title}</h1><small>{escape(session.model_name or '')} · {len(sections)} 条记录</small></header>
<main>{''.join(sections)}</main></body></html>""".encode("utf-8")


def export_session(session: "AgentSession", output_path: str | Path, kind: Literal["html", "jsonl"]) -> Path:
    if not isinstance(output_path, (str, Path)) or not str(output_path).strip():
        raise ValueError("导出需要目标路径")
    raw = session.cwd / Path(output_path)
    if raw.suffix.lower() != "." + kind or raw.is_symlink():
        raise ValueError(f"目标必须为新的 .{kind} 文件")
    target = raw.resolve()
    if not target.is_relative_to(session.cwd) or target == session.cwd:
        raise ValueError("导出目标必须位于工作区内")
    if any(":" in part or not part.isprintable() or part.endswith((" ", "."))
           for part in target.relative_to(session.cwd).parts):
        raise ValueError("无效的导出路径")
    data = session.jsonl_snapshot() if kind == "jsonl" else render_html(session)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(data)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return target
