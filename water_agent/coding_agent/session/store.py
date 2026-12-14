"""Water Agent v1 会话存储。一个文件同一时间只由一个实例追加。"""

import json
import os
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from os import SEEK_END
from pathlib import Path
from typing import BinaryIO, Self
from uuid import uuid4

from water_agent.agent.messages import (
    check_tool_pairs,
    interrupted_tool_result,
    iter_replay,
    pending_tool_calls,
)
from water_agent.ai.messages import validate_message
from water_agent.coding_agent.compaction.files import validate_files, with_files
from water_agent.coding_agent.session.usage import UsageStats


def session_directory(cwd: Path, user_dir: Path, override: str | Path | None) -> Path:
    """CLI 和 SDK 共享会话目录。cwd 由调用方解析为绝对路径。"""
    if override is not None:
        return (cwd / Path(override).expanduser()).resolve()
    workspace = os.path.normcase(str(cwd))
    key = sha256(workspace.encode("utf-8")).hexdigest()[:16]
    return user_dir / "sessions" / key


def _record(kind: str) -> dict:
    return {"type": kind, "id": uuid4().hex, "timestamp": datetime.now(UTC).isoformat()}


def _encode(row: dict) -> bytes:
    text = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return (text + "\n").encode("utf-8")


def _validate_model_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip() or not name.isprintable():
        raise ValueError("模型名必须为非空的可打印文本")
    return name.strip()


def validate_tags(tags: object) -> list[str]:
    if not isinstance(tags, list) or len(tags) > 32 or any(
        not isinstance(tag, str) or not tag or len(tag) > 64 or not tag.isprintable()
        or any(c.isspace() for c in tag) for tag in tags
    ):
        raise ValueError("最多 32 个标签，每个标签为 1 到 64 个非空白可打印字符")
    return list(dict.fromkeys(tags))


def validate_session_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip() or not name.isprintable() or len(name.strip()) > 200:
        raise ValueError("会话名必须为 1 到 200 个可打印字符")
    return name.strip()


def page_bounds(offset: int, limit: int | None) -> slice:
    if type(offset) is not int or offset < 0 or (limit is not None and (type(limit) is not int or limit <= 0)):
        raise ValueError("offset 必须为非负整数，limit 必须为正整数")
    return slice(offset, None if limit is None else offset + limit)


def _decode_record(raw: bytes) -> dict:
    if not raw.endswith(b"\n"):
        raise ValueError("记录缺少行尾换行")
    row = json.loads(raw.decode("utf-8"))
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
        raise ValueError("缺少有效的记录 ID")
    timestamp = row.get("timestamp")
    if not isinstance(timestamp, str) or datetime.fromisoformat(timestamp).tzinfo is None:
        raise ValueError("缺少带时区的时间戳")
    return row


def _check_header(row: dict) -> None:
    version = row.get("version")
    if row.get("type") != "session" or type(version) is not int or version != 1:
        raise ValueError("文件头或版本错误")
    cwd = row.get("cwd")
    if not isinstance(cwd, str) or not Path(cwd).is_absolute():
        raise ValueError("工作目录应为绝对路径")


@dataclass(frozen=True)
class SessionContext:
    """活动路径中最近的摘要和仍需发送的原文条目。"""

    summary: str | None
    entries: list[dict]
    files: dict | None = None

    @classmethod
    def after_compaction(cls, summary: str, kept: list[dict], files: dict | None = None) -> Self:
        """落盘前预览与重新打开时使用同一规则，去掉旧窗口的用量。"""
        entries = []
        for row in kept:
            if row["type"] == "message":
                message = row["message"].copy()
                message.pop("usage", None)
                message.pop("usage_context", None)
                entries.append({**row, "message": message})
        return cls(summary, entries, files)

    def replay_entries(self) -> list[dict]:
        """按原记录下标取出模型可见条目，保留压缩切点对应的真实 ID。"""
        messages = (row["message"] for row in self.entries)
        return [self.entries[index] for index, _ in iter_replay(messages)]

    def to_messages(self) -> list[dict]:
        messages = []
        if self.summary is not None:
            content = with_files(self.summary, self.files)
            messages.append({
                "role": "user",
                "content": [{"type": "text", "text": f"以下是先前对话的历史摘要，仅供参考。\n\n{content}"}],
            })
        messages.extend(deepcopy(row["message"]) for row in self.replay_entries())
        return messages


def branch_summary_message(summary: str, files: dict | None) -> dict:
    text = "以下是离开分支时保留的摘要，仅供参考。\n\n" + with_files(summary, files)
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def build_session_context(rows: list[dict]) -> SessionContext:
    """仅从目标路径选择最后一个压缩节点。保留消息的 ID 供下次压缩定位。"""
    rows = [
        {**row, "type": "message", "message": branch_summary_message(row["summary"], row.get("files"))}
        if row["type"] == "branch_summary" else row for row in rows
    ]
    for index in range(len(rows) - 1, -1, -1):
        node = rows[index]
        if node["type"] != "compaction":
            continue
        start = next(i for i in range(index) if rows[i]["id"] == node["first_kept_entry_id"])
        context = SessionContext.after_compaction(node["summary"], rows[start:index], node.get("files"))
        context.entries.extend(rows[index + 1:])
        return context
    return SessionContext(None, rows)


@dataclass(frozen=True)
class SessionInfo:
    path: Path
    session_id: str
    modified: datetime
    preview: str
    is_fork: bool = False


def _read_preview(file: BinaryIO) -> str | None:
    """最多扫描 64 KiB 正文。跳过模型记录，尚无消息的会话不参与恢复。"""
    remaining = 64 * 1024
    has_message = False
    while remaining:
        raw = file.readline(remaining)
        if not raw:
            return "（无用户文本）" if has_message else None
        remaining -= len(raw)
        try:
            row = _decode_record(raw)
            if row.get("type") in ("model_change", "session_name", "session_tags"):
                continue
            if row.get("type") != "message" or "message" not in row:
                return "（无法预览）"
            message = row["message"]
            validate_message(message, allow_system=False)
        except ValueError:
            return "（无法预览）"
        has_message = True
        if message["role"] != "user":
            continue
        text = " ".join(block["text"] for block in message["content"] if block["type"] == "text")
        text = text[:message.get("prompt_length")]
        printable = "".join(c if c.isprintable() else " " for c in text)
        clean = " ".join(printable.split()) or "（无用户文本）"
        return clean if len(clean) <= 60 else clean[:59] + "…"
    return "（无法预览）"


def _iter_sessions(directory: str | Path, cwd: str | Path) -> Iterator[SessionInfo]:
    workspace = Path(cwd).resolve()
    try:
        paths = list(Path(directory).resolve().iterdir())
    except FileNotFoundError:
        return

    candidates = []
    for path in paths:
        if path.suffix != ".jsonl" or path.is_symlink() or not path.is_file():
            continue
        try:
            candidates.append((path.stat().st_mtime_ns, path.name, path))
        except FileNotFoundError:
            continue

    for mtime, _, path in sorted(candidates, reverse=True):
        try:
            with path.open("rb") as file:
                header = _decode_record(file.readline(256 * 1024))
                _check_header(header)
                if Path(header["cwd"]) != workspace:
                    continue
                preview = _read_preview(file)
        except (ValueError, FileNotFoundError):
            continue
        if preview is not None:
            modified = datetime.fromtimestamp(mtime / 1_000_000_000, UTC)
            yield SessionInfo(path, header["id"], modified, preview, is_fork="parent_session_id" in header)


class SessionStore:
    def __init__(self, path: Path):
        self._path = path
        self._entries: dict[str, dict] = {}
        self._leaf_id: str | None = None
        self._size = 0
        self._header: dict = {}
        self._model_name: str | None = None
        self.name: str | None = None
        self.tags: list[str] = []
        self.usage_snapshot: dict | None = None

    @staticmethod
    def new_header(cwd: str | Path) -> dict:
        """预先分配会话标识。输出首条事件时无需创建空会话文件。"""
        return {**_record("session"), "version": 1, "cwd": str(Path(cwd).resolve())}

    @property
    def header(self) -> dict:
        return deepcopy(self._header)

    @classmethod
    def create(cls, path: str | Path, *, cwd: str | Path, header: dict | None = None) -> Self:
        """独占创建，避免覆盖同名历史。"""
        store = cls(Path(path).resolve())
        data = _encode(cls.new_header(cwd) if header is None else header)
        store._header = _decode_record(data)
        _check_header(store._header)
        if Path(store._header["cwd"]) != Path(cwd).resolve():
            raise ValueError("会话头与当前工作目录不符")
        store._path.parent.mkdir(parents=True, exist_ok=True)
        with store._path.open("xb") as file:
            file.write(data)
        store._size = len(data)
        return store

    @classmethod
    def open(cls, path: str | Path) -> Self:
        """依次重放消息和分支切换，按行报告文件损坏的位置。"""
        store = cls(Path(path).resolve())
        seen: set[str] = set()
        with store._path.open("rb") as file:
            for number, raw in enumerate(file, start=1):
                try:
                    row = _decode_record(raw)
                    if row["id"] in seen:
                        raise ValueError("记录 ID 重复")
                    seen.add(row["id"])
                    if number == 1:
                        _check_header(row)
                        store._header = row
                        continue

                    if row.get("type") == "model_change":
                        store._model_name = _validate_model_name(row.get("model_name"))
                        continue
                    if row.get("type") == "session_tags":
                        store.tags = validate_tags(row.get("tags"))
                        continue
                    if row.get("type") == "session_name":
                        store.name = validate_session_name(row.get("name"))
                        continue
                    if row.get("type") == "branch":
                        store._leaf_id = store._checked_target(row.get("target_id"))
                        continue
                    if row.get("type") == "branch_summary":
                        store._checked_target(row.get("parent_id"))
                        if not isinstance(row.get("summary"), str) or not row["summary"].strip():
                            raise ValueError("分支摘要不能为空")
                        if not isinstance(row.get("from_id"), str) or not row["from_id"]:
                            raise ValueError("分支摘要缺少来源")
                        # fork 仅复制父链，离开的路径可以位于原会话。
                        if "parent_session_id" not in store._header and row["from_id"] != store._leaf_id:
                            raise ValueError("分支摘要来源与当前分支不一致")
                        if "files" in row:
                            validate_files(row["files"])
                        store._index_entry(row)
                        continue
                    if row.get("type") not in ("message", "compaction"):
                        raise ValueError("未知的条目类型")
                    if "parent_id" not in row or row["parent_id"] != store._leaf_id:
                        raise ValueError("父节点与当前会话位置不符")
                    if row["type"] == "compaction":
                        store._check_compaction(row)
                    else:
                        validate_message(row.get("message"), allow_system=False)
                    store._index_entry(row)
                except ValueError as error:
                    raise ValueError(f"{store._path} 第 {number} 行损坏，{error}") from error
            store._size = file.tell()
        if not seen:
            raise ValueError(f"{store._path} 第 1 行缺少文件头")
        return store

    @classmethod
    def list_sessions(cls, directory: str | Path, *, cwd: str | Path) -> list[SessionInfo]:
        return list(_iter_sessions(directory, cwd))

    @classmethod
    def open_selected(cls, info: SessionInfo, *, cwd: str | Path) -> Self:
        """根据用户看到的列表项恢复，不重新排序或自动改选。"""
        store = cls.open_for_workspace(info.path, cwd=cwd)
        if store._header["id"] != info.session_id:
            raise ValueError("所选会话已变化或不属于当前工作区，请重新选择")
        return store

    @classmethod
    def open_for_workspace(cls, path: str | Path, *, cwd: str | Path) -> Self:
        """打开指定工作区的非空会话，并校验当前分支的工具配对。"""
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("所选会话文件已变化，请重新选择")
        store = cls.open(path)
        if Path(store._header["cwd"]) != Path(cwd).resolve() or not store._entries:
            raise ValueError("所选会话已变化或不属于当前工作区，请重新选择")
        # 只有活动路径末尾缺少结果时可以恢复，历史中段仍须完整。
        store._pending_tool_calls()
        return store

    @classmethod
    def open_recent(cls, directory: str | Path, *, cwd: str | Path) -> Self | None:
        info = next(_iter_sessions(directory, cwd), None)
        return cls.open_selected(info, cwd=cwd) if info is not None else None

    @property
    def leaf_id(self) -> str | None:
        """当前分支停留的节点。它可以已经有其他子节点。"""
        return self._leaf_id

    def _path_to(self, entry_id: str | None) -> list[dict]:
        """只在内部使用原条目，给外部调用方的结果另做深拷贝。"""
        path = []
        while entry_id is not None:
            if entry_id not in self._entries:
                raise ValueError("会话节点不存在")
            row = self._entries[entry_id]
            path.append(row)
            entry_id = row["parent_id"]
        path.reverse()
        return path

    def get_branch(self, entry_id: str | None = None) -> list[dict]:
        """查看指定节点的路径，省略 ID 时查看当前分支。"""
        target = self._leaf_id if entry_id is None else entry_id
        return deepcopy(self._path_to(target))

    def get_tree(self) -> list[dict]:
        """按写入顺序构造树，逐条复制，避免递归遍历深层子节点。"""
        roots: list[dict] = []
        nodes: dict[str, dict] = {}
        for entry_id, row in self._entries.items():
            node: dict = {"entry": deepcopy(row), "children": []}
            nodes[entry_id] = node
            parent_id = row["parent_id"]
            if parent_id is None:
                roots.append(node)
            else:
                nodes[parent_id]["children"].append(node)
        return roots

    def get_messages(self) -> list[dict]:
        """返回活动路径中完整的原始消息，不合成摘要。"""
        return [deepcopy(row["message"]) for row in self._path_to(self._leaf_id) if row["type"] == "message"]

    def get_entries(self, *, since: str | None = None, limit: int | None = None) -> list[dict]:
        """按追加顺序返回所有分支的树节点，游标本身不包含在结果中。"""
        page_bounds(0, limit)
        if since is not None and (not isinstance(since, str) or since not in self._entries):
            raise ValueError("since 不是已有的会话节点")
        entries = []
        for key, row in self._entries.items():
            if since is not None:
                if since == key:
                    since = None
                continue
            entries.append(deepcopy(row))
            if len(entries) == limit:
                break
        return entries

    def set_tags(self, tags: list[str]) -> None:
        tags = validate_tags(tags)
        if self.tags != tags:
            self._write_row({**_record("session_tags"), "tags": tags})
            self.tags = tags

    def set_name(self, name: str) -> None:
        name = validate_session_name(name)
        if self.name != name:
            self._write_row({**_record("session_name"), "name": name})
            self.name = name

    def snapshot_jsonl(self) -> bytes:
        if self._path.is_symlink():
            raise ValueError("会话路径已变化")
        data = self._path.read_bytes()
        if len(data) != self._size or _decode_record(data.partition(b"\n")[0] + b"\n") != self._header:
            raise RuntimeError("会话文件已变化，请重新打开会话")
        return data

    @classmethod
    def memory_jsonl(cls, cwd: Path, session_id: str, name: str | None, model: str | None,
                     messages: list[dict], usage: UsageStats, tags: list[str] | None = None) -> bytes:
        rows = [{**cls.new_header(cwd), "id": session_id}]
        if tags:
            rows.append({**_record("session_tags"), "tags": validate_tags(tags)})
        if name:
            rows.append({**_record("session_name"), "name": name})
        if model:
            rows.append({**_record("model_change"), "model_name": model})
        parent = None
        for message in messages:
            if message["role"] == "system":
                continue
            validate_message(message, allow_system=False)
            row = {**_record("message"), "parent_id": parent, "message": message}
            rows.append(row)
            parent = row["id"]
        if parent is None:
            raise ValueError("空会话没有可恢复的记录")
        rows[-1]["usage_totals"] = asdict(usage)
        return b"".join(_encode(row) for row in rows)

    def _pending_tool_calls(self) -> list[dict]:
        rows = self._path_to(self._leaf_id)
        try:
            return pending_tool_calls(row["message"] for row in rows if row["type"] == "message")
        except ValueError as error:
            raise ValueError(f"{self._path} 活动分支{error}") from error

    def recovery_results(self) -> list[dict]:
        """给中断的尾部生成可追溯的未知结果。读取本身不写盘，也不执行工具。"""
        return [interrupted_tool_result(call) for call in self._pending_tool_calls()]

    def _check_compaction(self, row: dict) -> None:
        if "files" in row:
            validate_files(row["files"])
        summary = row.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("压缩摘要必须为非空文本")
        tokens = row.get("tokens_before")
        if type(tokens) is not int or tokens < 0:
            raise ValueError("压缩前用量必须为非负整数")
        path = self._path_to(self._leaf_id)
        if not path or path[-1]["type"] == "compaction":
            raise ValueError("当前没有可压缩的新消息")
        entries = build_session_context(path).entries
        kept = row.get("first_kept_entry_id")
        index = next((i for i, entry in enumerate(entries) if entry["id"] == kept), None)
        if index is None or index == 0:
            raise ValueError("压缩保留起点必须在当前上下文中且前面有待压缩消息")
        messages = [entry["message"] for entry in entries]
        check_tool_pairs(messages[:index])
        check_tool_pairs(messages[index:])

    def append_compaction(self, summary: str, first_kept_entry_id: str, tokens_before: int,
                          *, files: dict | None = None, usage: UsageStats | None = None) -> str:
        """在当前叶子下追加摘要。只有落盘成功才推进树的位置。"""
        row = {
            **_record("compaction"), "parent_id": self._leaf_id, "summary": summary,
            "first_kept_entry_id": first_kept_entry_id, "tokens_before": tokens_before,
        }
        if usage is not None:
            row["usage_totals"] = asdict(usage)
        elif self.usage_snapshot is not None:
            row["usage_totals"] = self.usage_snapshot
        if files is not None:
            row["files"] = deepcopy(files)
        self._check_compaction(row)
        self._write_row(row)
        self._index_entry(row)
        return row["id"]

    def _checked_target(self, entry_id: object) -> str:
        if not isinstance(entry_id, str) or entry_id not in self._entries:
            raise ValueError("分支目标必须是已有的会话节点")
        check_tool_pairs([row["message"] for row in self._path_to(entry_id) if row["type"] == "message"])
        return entry_id

    def departing_entries(self, target_id: str) -> tuple[str | None, list[dict]]:
        """两条父链的公共前缀之后，只返回将离开的那条路径。"""
        target = self._path_to(self._checked_target(target_id))
        active = self._path_to(self._leaf_id)
        count = 0
        for a, b in zip(active, target):
            if a["id"] != b["id"]:
                break
            count += 1
        return (active[count - 1]["id"] if count else None), deepcopy(active[count:])

    def append_branch_summary(self, target_id: str, summary: str, files: dict, usage: UsageStats) -> str:
        """用一行同时提交切换和摘要，不先写 branch，避免失败时停在目标分支。"""
        target = self._checked_target(target_id)
        if not self._leaf_id or self._leaf_id == target or not isinstance(summary, str) or not summary.strip():
            raise ValueError("分支摘要或切换目标无效")
        validate_files(files)
        row = {**_record("branch_summary"), "parent_id": target, "from_id": self._leaf_id,
               "summary": summary, "files": deepcopy(files), "usage_totals": asdict(usage)}
        self._write_row(row)
        self._index_entry(row)
        return row["id"]

    def branch(self, entry_id: str) -> None:
        """持久化当前选择。下一条消息才会创建新的子节点。"""
        target = self._checked_target(entry_id)
        if target == self._leaf_id:
            return
        self._write_row({**_record("branch"), "target_id": target})
        self._leaf_id = target

    @property
    def path(self) -> Path:
        return self._path

    @property
    def model_name(self) -> str | None:
        """会话最近保存的模型名。旧文件可能没有模型记录。"""
        return self._model_name

    def append_model_change(self, model_name: str) -> None:
        """按会话记录模型选择，不改变消息树的当前节点。"""
        name = _validate_model_name(model_name)
        if name == self._model_name:
            return
        self._write_row({**_record("model_change"), "model_name": name})
        self._model_name = name

    def fork(self, entry_id: str, *, model_name: str | None = None, include: bool = False) -> Self:
        """默认复制所选节点之前的路径。clone 复制到当前叶子，包含叶子本身。"""
        if not isinstance(entry_id, str) or entry_id not in self._entries:
            raise ValueError("复制目标必须是已有的消息节点")
        rows = self._path_to(entry_id if include else self._entries[entry_id]["parent_id"])
        check_tool_pairs([row["message"] for row in rows if row["type"] == "message"])

        header = {
            **_record("session"),
            "version": 1,
            "cwd": self._header["cwd"],
            "parent_session_id": self._header["id"],
            ("clone_at_id" if include else "fork_before_id"): entry_id,
        }
        target = type(self)(self._path.with_name(f"{header['id']}.jsonl"))
        target._header = header
        target.name = self.name
        target.tags = self.tags.copy()
        target._model_name = self._model_name if model_name is None else _validate_model_name(model_name)
        # 文件名冲突时直接抛错，清理范围仅限本次成功创建的文件。
        file = target.path.open("xb")
        try:
            with file:
                file.write(_encode(header))
                if target.tags:
                    file.write(_encode({**_record("session_tags"), "tags": target.tags}))
                if target.name is not None:
                    file.write(_encode({**_record("session_name"), "name": target.name}))
                if target._model_name is not None:
                    file.write(_encode({**_record("model_change"), "model_name": target._model_name}))
                for row in rows:
                    file.write(_encode(row))
                    target._index_entry(deepcopy(row))
                target._size = file.tell()
        except BaseException:
            target.path.unlink(missing_ok=True)
            raise
        return target

    def _write_row(self, row: dict) -> None:
        data = _encode(row)
        with self._path.open("r+b", buffering=0) as file:
            if file.seek(0, SEEK_END) != self._size:
                raise RuntimeError("会话文件长度已变化，请重新打开会话")
            try:
                if file.write(data) != len(data):
                    raise OSError("会话记录写入不完整")
            except OSError:
                # 单写者约定下只撤销本次追加，保留最后一个完整的 JSONL 行。
                file.truncate(self._size)
                raise
        self._size += len(data)

    def _index_entry(self, row: dict) -> None:
        if "usage_totals" in row:
            UsageStats.restore(row["usage_totals"])
            self.usage_snapshot = row["usage_totals"]
        self._entries[row["id"]] = row
        self._leaf_id = row["id"]

    def restore_usage(self) -> UsageStats:
        """快照覆盖所有已完成请求。旧文件只统计保存过的助手用量。"""
        if self.usage_snapshot is not None:
            return UsageStats.restore(self.usage_snapshot)
        totals = UsageStats()
        for row in self._entries.values():
            message = row.get("message", {})
            if message.get("role") == "assistant":
                totals.record(message.get("usage"))
        return totals

    def append_message(self, message: dict) -> str:
        validate_message(message, allow_system=False)
        row = {**_record("message"), "parent_id": self._leaf_id, "message": deepcopy(message)}
        if message["role"] == "assistant" and self.usage_snapshot is not None:
            row["usage_totals"] = self.usage_snapshot
        self._write_row(row)
        self._index_entry(row)
        return row["id"]
