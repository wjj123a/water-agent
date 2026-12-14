from difflib import unified_diff


def clean(text: str) -> str:
    return "".join(c if c.isprintable() or c in "\n\t" else "?" for c in text.replace("\r\n", "\n"))


def edit_diff(arguments: dict) -> str:
    # 仅显示已成功应用的替换块，不重复打开文件或假定文件仍在原位置。
    lines = []
    for edit in arguments.get("edits", []):
        if not isinstance(edit, dict):
            continue
        before, after = edit.get("oldText"), edit.get("newText")
        if not isinstance(before, str) or not isinstance(after, str):
            continue
        if len(before) + len(after) > 32768:
            lines.append("替换片段过长，省略差异。")
            continue
        delta = unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True), lineterm="")
        lines.extend(line.rstrip("\r\n") for line in list(delta)[2:])
    return "\n".join(lines)
