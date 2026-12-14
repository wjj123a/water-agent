"""只根据能配对的成功工具回执，生成摘要附带的文件清单。"""

import json
import posixpath


def validate_files(files: object) -> None:
    if not isinstance(files, dict) or set(files) != {"read", "modified"}:
        raise ValueError("无效的摘要文件清单")
    for paths in files.values():
        if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
            raise ValueError("摘要文件路径必须为非空文本")


def collect_files(messages: list[dict], previous: list[dict] | None = None) -> dict:
    read: set[str] = set()
    modified: set[str] = set()
    for files in previous or []:
        validate_files(files)
        read.update(files["read"])
        modified.update(files["modified"])
    pending: dict[str, dict] = {}
    for message in messages:
        if message["role"] == "assistant":
            pending = {b["id"]: b for b in message["content"] if b["type"] == "tool_call"}
        elif message["role"] == "tool_result":
            call = pending.pop(message["tool_call_id"], None)
            if (not call or call["name"] != message["tool_name"] or call.get("arguments_error")
                    or message.get("is_error") is not False or message.get("is_synthetic") or message.get("status")):
                continue
            path = call["arguments"].get("path")
            if not isinstance(path, str) or not path.strip():
                continue
            path = posixpath.normpath(path.replace("\\", "/"))
            if call["name"] == "read":
                read.add(path)
            elif call["name"] in ("write", "edit"):
                modified.add(path)
        else:
            pending.clear()
    return {"read": sorted(read - modified), "modified": sorted(modified)}


def with_files(summary: str, files: dict | None) -> str:
    if not files or not any(files.values()):
        return summary
    return summary + "\n\n文件操作记录（read 仅读，modified 已修改）\n" + json.dumps(files, ensure_ascii=False)
