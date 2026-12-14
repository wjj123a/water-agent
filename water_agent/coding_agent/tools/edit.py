import re
from bisect import bisect_left
from pathlib import Path
from shutil import copymode
from tempfile import TemporaryDirectory

from water_agent.coding_agent.tools.file_mutation import mutate_file

EDIT_TOOL_DEFINITION = {
    "name": "edit",
    "description": "按旧文本定位并替换文件中的片段。每项旧文本必须在原文中唯一匹配，且各项匹配不能重叠。",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "edits": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "oldText": {"type": "string", "minLength": 1},
                        "newText": {"type": "string"},
                    },
                    "required": ["oldText", "newText"],
                },
            },
        },
        "required": ["path", "edits"],
    },
}

_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def _apply_edits(original: str, edits: list[dict[str, str]]) -> str:
    if not isinstance(edits, list) or not edits:
        raise ValueError("edits must contain at least one replacement")

    normalized = _LINE_BREAK.sub("\n", original)
    crlf_offsets = [match.start() - index for index, match in enumerate(re.finditer(r"\r\n", original))]
    first_line_break = _LINE_BREAK.search(original)
    default_line_break = first_line_break.group() if first_line_break else "\n"
    replacements = []

    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError("Each edit must provide string oldText and newText")
        old_text = edit.get("oldText")
        new_text = edit.get("newText")
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            raise ValueError("Each edit must provide string oldText and newText")
        if not old_text:
            raise ValueError("oldText must not be empty")

        old_text = _LINE_BREAK.sub("\n", old_text)
        start = normalized.find(old_text)
        if start == -1:
            raise ValueError("Old text not found. Re-read the file and use the exact text.")
        if normalized.find(old_text, start + 1) != -1:
            raise ValueError("Old text matches multiple locations. Include more surrounding text.")

        end = start + len(old_text)
        original_start = start + bisect_left(crlf_offsets, start)
        original_end = end + bisect_left(crlf_offsets, end)
        matched_line_break = _LINE_BREAK.search(original, original_start, original_end)
        line_break = matched_line_break.group() if matched_line_break else default_line_break
        replacement = _LINE_BREAK.sub(line_break, new_text)
        replacements.append((original_start, original_end, replacement))

    replacements.sort()
    parts: list[str] = []
    last_end = 0
    for start, end, replacement in replacements:
        if start < last_end:
            raise ValueError("Edits overlap. Combine them into one replacement.")
        parts.extend((original[last_end:start], replacement))
        last_end = end
    parts.append(original[last_end:])
    return "".join(parts)


def _edit_file(target: Path, edits: list[dict[str, str]]) -> None:
    target = target.resolve(strict=True)
    original = target.read_bytes().decode("utf-8")
    updated = _apply_edits(original, edits).encode("utf-8")

    with TemporaryDirectory(dir=target.parent) as directory:
        replacement = Path(directory) / target.name
        replacement.write_bytes(updated)
        copymode(target, replacement)
        replacement.replace(target)


def create_edit_tool(cwd: str | Path):
    workspace = Path(cwd)

    async def edit(path: str, edits: list[dict[str, str]]) -> list[dict[str, str]]:
        await mutate_file(workspace / path, lambda target: _edit_file(target, edits))
        return [{"type": "text", "text": f"Successfully replaced {len(edits)} block(s) in {path}."}]

    return edit
