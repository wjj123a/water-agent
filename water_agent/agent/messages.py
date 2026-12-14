"""Agent、模型适配器和会话存储共用的内部消息契约。"""

from collections.abc import Iterable, Iterator
from typing import Literal, NotRequired, TypedDict, cast


class TextBlock(TypedDict):
    type: Literal["text"]
    text: str


class ImageBlock(TypedDict):
    type: Literal["image"]
    mime_type: str
    data: str


class ToolCall(TypedDict):
    type: Literal["tool_call"]
    id: str
    name: str
    arguments: dict[str, object]
    arguments_error: NotRequired[str]


class SystemMessage(TypedDict):
    role: Literal["system"]
    content: list[TextBlock]


class UserMessage(TypedDict):
    role: Literal["user"]
    content: list[TextBlock | ImageBlock]
    is_tool_attachment: NotRequired[bool]
    file_names: NotRequired[list[str]]
    prompt_length: NotRequired[int]


class AssistantMessage(TypedDict):
    role: Literal["assistant"]
    content: list[TextBlock | ToolCall]
    stop_reason: NotRequired[str | None]
    usage: NotRequired[dict]
    usage_context: NotRequired[dict]
    error_message: NotRequired[str]
    error_code: NotRequired[str]


class ToolResultMessage(TypedDict):
    role: Literal["tool_result"]
    tool_call_id: str
    tool_name: str
    content: list[TextBlock]
    is_error: NotRequired[bool]  # 早期 v1 回执没有记录此字段
    is_synthetic: NotRequired[bool]
    status: NotRequired[Literal["unknown", "skipped"]]


Message = SystemMessage | UserMessage | AssistantMessage | ToolResultMessage


def has_images(messages: Iterable[dict]) -> bool:
    return any(
        block["type"] == "image"
        for message in messages if message["role"] == "user"
        for block in message["content"]
    )


def _required_string(data: dict, field: str, prefix: str = "") -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{prefix}{field} 应为非空字符串")
    return value


def validate_message(message: object, *, allow_system: bool = True) -> Message:
    """校验单条消息并保留原字典。跨消息配对由 pending_tool_calls 负责。"""
    if not isinstance(message, dict):
        raise ValueError("消息应为字典")
    role = message.get("role")
    if role not in ("system", "user", "assistant", "tool_result"):
        raise ValueError("缺少或不支持的消息角色 role")
    if role == "system" and not allow_system:
        raise ValueError("会话文件不能保存 system 消息")
    if "is_tool_attachment" in message and (role != "user" or not isinstance(message["is_tool_attachment"], bool)):
        raise ValueError("is_tool_attachment 仅用于用户图片块，必须为布尔值")
    if "file_names" in message or "prompt_length" in message:
        if (role != "user" or type(message.get("prompt_length")) is not int or message["prompt_length"] < 0
                or not isinstance(message.get("file_names"), list)
                or not all(isinstance(name, str) for name in message["file_names"])):
            raise ValueError("附件预览信息无效")
    if role == "tool_result":
        _required_string(message, "tool_call_id")
        _required_string(message, "tool_name")
        if "is_error" in message and not isinstance(message["is_error"], bool):
            raise ValueError("is_error 应为布尔值")
        if "is_synthetic" in message and not isinstance(message["is_synthetic"], bool):
            raise ValueError("is_synthetic 应为布尔值")
        if "status" in message and message["status"] not in ("unknown", "skipped"):
            raise ValueError("工具中断状态 status 无效")
    if role == "assistant":
        if message.get("stop_reason") is not None and not isinstance(message["stop_reason"], str):
            raise ValueError("stop_reason 应为字符串或 None")
        if "usage" in message and not isinstance(message["usage"], dict):
            raise ValueError("usage 应为字典")
        for field in ("error_code", "error_message"):
            if field in message and not isinstance(message[field], str):
                raise ValueError(f"{field} 应为字符串")

    blocks = message.get("content")
    if not isinstance(blocks, list):
        raise ValueError("content 应为内容块列表")
    seen: set[str] = set()
    for index, block in enumerate(blocks):
        path = f"content[{index}]."
        if not isinstance(block, dict):
            raise ValueError(f"content[{index}] 应为字典")
        kind = block.get("type")
        if kind == "text":
            if not isinstance(block.get("text"), str):
                raise ValueError(f"{path}text 应为字符串")
        elif kind == "image" and role == "user":
            mime = _required_string(block, "mime_type", path)
            if not mime.startswith("image/") or not mime[6:].strip():
                raise ValueError(f"{path}mime_type 应为图片类型")
            _required_string(block, "data", path)
        elif kind == "tool_call" and role == "assistant":
            call_id = _required_string(block, "id", path)
            if call_id in seen:
                raise ValueError(f"{path}id 工具调用 ID 重复")
            seen.add(call_id)
            _required_string(block, "name", path)
            if not isinstance(block.get("arguments"), dict):
                raise ValueError(f"{path}arguments 应为字典")
            if "arguments_error" in block:
                _required_string(block, "arguments_error", path)
        else:
            raise ValueError(f"{path}type 缺失或不适用于 {role} 消息")
    return cast(Message, message)


def validate_text_result(result: object) -> list[dict]:
    """当前工具和扩展钩子只返回文本块。丢弃未声明的扩展数据。"""
    if not isinstance(result, list) or not all(
        isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        for block in result
    ):
        raise ValueError("工具必须返回文本块列表")
    return [{"type": "text", "text": block["text"]} for block in result]


def interrupted_tool_result(call: dict, *, skipped: bool = False) -> dict:
    """只有确认未启动的工具才能标为跳过。中断时可能已经产生副作用。"""
    text = (
        "任务已取消，此调用已跳过，工具未执行。" if skipped
        else "上次会话中断，工具执行结果未知。请先核实实际状态，不要自动重试。"
    )
    return {
        "role": "tool_result",
        "tool_call_id": call["id"],
        "tool_name": call["name"],
        "content": [{"type": "text", "text": text}],
        "is_error": True,
        "is_synthetic": True,
        "status": "skipped" if skipped else "unknown",
    }


def is_failed_reply(message: dict) -> bool:
    """失败和中止的助手回复只用于当次报告和诊断。"""
    return message["role"] == "assistant" and message.get("stop_reason") in ("error", "aborted")


def iter_replay(messages: Iterable[dict]) -> Iterator[tuple[int, dict]]:
    """保留原始下标，供工具配对定位错误、压缩定位原节点。"""
    skipped: set[str] = set()
    for index, message in enumerate(messages):
        try:
            validate_message(message)
        except ValueError as error:
            raise ValueError(f"第 {index + 1} 条消息的{error}") from error
        if is_failed_reply(message):
            skipped = {
                block["id"] for block in message["content"]
                if block["type"] == "tool_call" and isinstance(block.get("id"), str)
            }
            continue
        if message["role"] != "tool_result":
            skipped.clear()
        elif skipped and message.get("is_synthetic") is True:
            # 旧版恢复逻辑可能为未执行的失败调用生成过占位结果。
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str) and call_id in skipped:
                skipped.remove(call_id)
                continue
        yield index, message


def _check_pairs(rows: Iterable[tuple[int, dict]], *, allow_incomplete: bool = False) -> list[dict]:
    """使用原始消息位置报告错误。仅恢复会话时允许尾部缺少结果。"""
    pending: dict[str, dict] = {}
    for offset, message in rows:
        index = offset + 1
        if message["role"] == "tool_result":
            call_id = message["tool_call_id"]
            if call_id not in pending:
                raise ValueError(f"第 {index} 条消息的工具结果没有对应的请求")
            if message["tool_name"] != pending[call_id]["name"]:
                raise ValueError(f"第 {index} 条消息的 tool_name 与工具调用不符")
            del pending[call_id]
            continue
        if pending:
            raise ValueError(f"第 {index} 条消息之前的工具调用缺少结果")
        if message["role"] == "assistant":
            for block in message["content"]:
                if block["type"] == "tool_call":
                    pending[block["id"]] = block
    if pending and not allow_incomplete:
        raise ValueError("历史末尾的工具调用缺少结果")
    return list(pending.values())


def pending_tool_calls(messages: Iterable[dict]) -> list[dict]:
    """按调用顺序返回末尾待配对的工具块。"""
    return _check_pairs(iter_replay(messages), allow_incomplete=True)


def check_tool_pairs(messages: list[dict]) -> None:
    """分支、复制和压缩的切点必须落在完整批次之外。"""
    _check_pairs(iter_replay(messages))


def replay_history(messages: Iterable[dict]) -> list[dict]:
    """在发给模型之前校验完整历史，复用同一次过滤和字段检查的结果。"""
    rows = list(iter_replay(messages))
    _check_pairs(rows)
    return [message for _, message in rows]
