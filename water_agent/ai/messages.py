"""Agent、模型适配器和会话存储共用的内部消息契约。"""

from collections.abc import Iterable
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
