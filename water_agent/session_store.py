"""Water Agent v1 会话存储。一个文件同一时间只由一个实例追加。"""

import json
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from os import SEEK_END
from pathlib import Path
from typing import BinaryIO, Self
from uuid import uuid4


def _record(kind: str) -> dict:
    return {"type": kind, "id": uuid4().hex, "timestamp": datetime.now(UTC).isoformat()}


def _encode(row: dict) -> bytes:
    text = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return (text + "\n").encode("utf-8")


def _validate_model_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip() or not name.isprintable():
        raise ValueError("模型名必须为非空的可打印文本")
    return name.strip()


def _check_message(message: object) -> None:
    if not isinstance(message, dict) or message.get("role") not in ("user", "assistant", "tool_result"):
        raise ValueError("只能保存用户、助手或工具结果消息")
    blocks = message.get("content")
    if not isinstance(blocks, list) or not all(
        isinstance(block, dict) and isinstance(block.get("type"), str) for block in blocks
    ):
        raise ValueError("content 应为内容块列表")
    for block in blocks:
        if block["type"] == "text" and not isinstance(block.get("text"), str):
            raise ValueError("文本块缺少有效的 text 字段")
        if block["type"] == "tool_call" and (
            message["role"] != "assistant"
            or not isinstance(block.get("name"), str)
            or not block["name"]
            or "arguments" not in block
        ):
            raise ValueError("工具调用的角色、名称或参数无效")
        if block["type"] == "image" and not all(
            isinstance(block.get(key), str) and block[key] for key in ("mime_type", "data")
        ):
            raise ValueError("图片块缺少有效的 mime_type 或 data 字段")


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


def _check_tool_pairs(messages: list[dict]) -> None:
    """历史中的每组工具请求必须在下一条普通消息前收到全部结果。"""
    pending: set[str] = set()
    for message in messages:
        if message["role"] == "tool_result":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending:
                raise ValueError("工具结果没有对应的请求")
            pending.remove(call_id)
            continue
        if pending:
            raise ValueError("历史中的工具调用缺少结果")
        if message["role"] == "assistant":
            for block in message["content"]:
                if block["type"] == "tool_call":
                    call_id = block.get("id")
                    if not isinstance(call_id, str) or not call_id or call_id in pending:
                        raise ValueError("工具调用 ID 无效或重复")
                    pending.add(call_id)
    if pending:
        raise ValueError("历史末尾的工具调用缺少结果")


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
            if row.get("type") == "model_change":
                continue
            if row.get("type") != "message" or "message" not in row:
                return "（无法预览）"
            message = row["message"]
            _check_message(message)
        except ValueError:
            return "（无法预览）"
        has_message = True
        if message["role"] != "user":
            continue
        text = " ".join(block["text"] for block in message["content"] if block["type"] == "text")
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

    @classmethod
    def create(cls, path: str | Path, *, cwd: str | Path) -> Self:
        """独占创建，避免覆盖同名历史。"""
        store = cls(Path(path).resolve())
        store._header = {**_record("session"), "version": 1, "cwd": str(Path(cwd).resolve())}
        header = _encode(store._header)
        store._path.parent.mkdir(parents=True, exist_ok=True)
        with store._path.open("xb") as file:
            file.write(header)
        store._size = len(header)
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
                    if row.get("type") == "branch":
                        store._leaf_id = store._checked_target(row.get("target_id"))
                        continue
                    if row.get("type") != "message":
                        raise ValueError("未知的条目类型")
                    if "parent_id" not in row or row["parent_id"] != store._leaf_id:
                        raise ValueError("父节点与当前会话位置不符")
                    _check_message(row.get("message"))
                    store._index_message(row)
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
        if info.path.is_symlink() or not info.path.is_file():
            raise ValueError("所选会话文件已变化，请重新选择")
        store = cls.open(info.path)
        if (
            store._header["id"] != info.session_id
            or Path(store._header["cwd"]) != Path(cwd).resolve()
            or not store._entries
        ):
            raise ValueError("所选会话已变化或不属于当前工作区，请重新选择")
        try:
            store._checked_target(store._leaf_id)
        except ValueError as error:
            raise ValueError(f"{info.path} {error}") from error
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
        """只交出活动路径中的内部消息，不包含分支操作或兄弟节点。"""
        return [deepcopy(row["message"]) for row in self._path_to(self._leaf_id)]

    def _checked_target(self, entry_id: object) -> str:
        if not isinstance(entry_id, str) or entry_id not in self._entries:
            raise ValueError("分支目标必须是已有的消息节点")
        _check_tool_pairs([row["message"] for row in self._path_to(entry_id)])
        return entry_id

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

    def fork(self, entry_id: str, *, model_name: str | None = None) -> Self:
        """将目标节点之前的祖先路径复制到同目录下的新会话。"""
        if not isinstance(entry_id, str) or entry_id not in self._entries:
            raise ValueError("复制目标必须是已有的消息节点")
        rows = self._path_to(self._entries[entry_id]["parent_id"])
        _check_tool_pairs([row["message"] for row in rows])

        header = {
            **_record("session"),
            "version": 1,
            "cwd": self._header["cwd"],
            "parent_session_id": self._header["id"],
            "fork_before_id": entry_id,
        }
        target = type(self)(self._path.with_name(f"{header['id']}.jsonl"))
        target._header = header
        target._model_name = self._model_name if model_name is None else _validate_model_name(model_name)
        # 文件名冲突时直接抛错，清理范围仅限本次成功创建的文件。
        file = target.path.open("xb")
        try:
            with file:
                file.write(_encode(header))
                if target._model_name is not None:
                    file.write(_encode({**_record("model_change"), "model_name": target._model_name}))
                for row in rows:
                    file.write(_encode(row))
                    target._index_message(deepcopy(row))
                target._size = file.tell()
        except BaseException:
            target.path.unlink(missing_ok=True)
            raise
        return target

    def _write_row(self, row: dict) -> None:
        data = _encode(row)
        with self._path.open("r+b") as file:
            if file.seek(0, SEEK_END) != self._size:
                raise RuntimeError("会话文件长度已变化，请重新打开会话")
            file.write(data)
        self._size += len(data)

    def _index_message(self, row: dict) -> None:
        self._entries[row["id"]] = row
        self._leaf_id = row["id"]

    def append_message(self, message: dict) -> str:
        _check_message(message)
        row = {**_record("message"), "parent_id": self._leaf_id, "message": deepcopy(message)}
        self._write_row(row)
        self._index_message(row)
        return row["id"]
