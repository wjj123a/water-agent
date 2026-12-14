"""Only display data crosses the native window boundary."""

from pathlib import Path

from markdown_it import MarkdownIt
from pygments import lex
from pygments.lexers import get_lexer_by_name
from pygments.token import Comment, Keyword, Literal, Name
from pygments.util import ClassNotFound

from water_agent.coding_agent.modes.presentation import edit_diff
from water_agent.coding_agent.session.store import SessionStore

_PARSER = MarkdownIt("commonmark", {"html": False}).enable("table")
_TAGS = {"p", "em", "strong", "ol", "ul", "li", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6",
         "table", "thead", "tbody", "tr", "th", "td"}


def _highlight(code: str, language: str) -> list[tuple[str, str]]:
    if not language or len(code) > 32000:
        return [("", code)]
    try:
        lexer = get_lexer_by_name(language, stripnl=False, ensurenl=False)
    except ClassNotFound:
        return [("", code)]
    styles = {Comment: "comment", Keyword: "kw", Literal: "lit", Name.Function: "fn", Name.Class: "fn"}
    return [(next((style for kind, style in styles.items() if token in kind), ""), text)
            for token, text in lex(code, lexer)]


def markdown(text: str) -> list[dict]:
    """输出白名单节点。链接只显示文字，禁止模型借远程图片发起请求。"""
    root: list[dict] = []
    stack = [root]
    for block in _PARSER.parse(text):
        for token in block.children or [block]:
            if token.type in ("fence", "code_block"):
                lang = (token.info.split() or [""])[0][:32]
                stack[-1].append({"tag": "pre", "lang": lang, "parts": _highlight(token.content, lang)})
            elif token.type in ("text", "image", "code_inline"):
                stack[-1].append({"tag": "code" if token.type == "code_inline" else "text", "text": token.content})
            elif token.type in ("softbreak", "hardbreak", "hr"):
                stack[-1].append({"tag": "hr" if token.type == "hr" else "br"})
            elif token.tag in _TAGS:
                if token.nesting == 1:
                    children: list[dict] = []
                    stack[-1].append({"tag": token.tag, "children": children})
                    stack.append(children)
                elif token.nesting == -1:
                    stack.pop()
    return root


def transcript(messages: list[dict]) -> list[dict]:
    output = []
    calls: dict[str, dict] = {}
    for item in messages:
        role = item["role"]
        if role == "system" or item.get("is_tool_attachment"):
            continue
        text = "".join(b["text"] for b in item["content"] if b["type"] == "text")
        if role == "tool_result":
            args = calls.pop(item["tool_call_id"], {})
            name = item["tool_name"]
            diff = edit_diff(args) if name == "edit" and not item.get("is_error") else ""
            output.append({"role": "tool", "name": name, "path": str(args.get("path", "")),
                           "error": bool(item.get("is_error")), "text": text, "diff": diff})
            continue
        calls.update({b["id"]: b["arguments"] for b in item["content"] if b["type"] == "tool_call"})
        if role == "user":
            images = sum(b["type"] == "image" for b in item["content"])
            output.append({"role": role, "text": text[:item.get("prompt_length")], "images": images,
                           "files": item.get("file_names", [])})
        elif text:
            output.append({"role": role, "text": text, "blocks": markdown(text)})
    return output


def history(directory: Path | None, cwd: Path) -> list[dict]:
    rows = []
    if directory:
        for info in SessionStore.list_sessions(directory, cwd=cwd):
            try:
                store = SessionStore.open_selected(info, cwd=cwd)
            except (OSError, ValueError):
                continue
            rows.append({"id": info.session_id, "title": store.name or info.preview, "tags": store.tags,
                         "preview": info.preview, "time": info.modified.timestamp(), "fork": info.is_fork})
    return rows
