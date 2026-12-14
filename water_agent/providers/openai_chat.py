import json
import math
from collections.abc import Callable

import httpx

from water_agent.agent.messages import validate_message


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("工具参数中的数字必须有限")
    return number


def _decode_tool_call(call_id: str, name: str, raw_arguments: str | None, *, truncated: bool) -> dict:
    """仅在调用拼接完成后解析。错误标记用于区分坏参数和合法的空对象。"""
    call = {"type": "tool_call", "id": call_id, "name": name, "arguments": {}}
    if truncated:
        return call
    try:
        arguments = json.loads(raw_arguments or "", parse_constant=_finite_float, parse_float=_finite_float)
    except (ValueError, TypeError, RecursionError):
        arguments = None
    if isinstance(arguments, dict):
        call["arguments"] = arguments
    else:
        call["arguments_error"] = "工具参数必须是有效的 JSON 对象，请重新生成完整参数。"
    return call


class ModelFailure(dict):
    """重试依据只在进程内传递，不进入 JSONL、提示词或错误事件。"""

    def __init__(self, message: dict, error: Exception, partial: bool):
        super().__init__(message)
        self.partial = partial
        self.status = getattr(error, "status_code", None)
        self.transient = isinstance(error, (TimeoutError, ConnectionError, httpx.TransportError)) or (
            type(error).__name__ in {"APITimeoutError", "APIConnectionError", "EndpointConnectionError",
                                     "ReadTimeoutError", "ConnectTimeoutError"}
        )
        response = getattr(error, "response", None)
        if isinstance(response, dict):
            self.status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code := response.get("Error", {}).get("Code"):
                self["error_code"] = code
        retry_after = getattr(response, "headers", {}).get("retry-after", "")
        self.retry_after_ms = int(retry_after) * 1000 if retry_after.isdecimal() and len(retry_after) <= 12 else 0


def build_model_error(error, text="", usage=None, *, partial=False):
    content = [{"type": "text", "text": text}] if text else []
    message = build_assistant_message(content, "error", usage)
    message["error_message"] = str(error)
    # 兼容直接提供 code 以及把错误放在 body.error 中的客户端。
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        body = body.get("error", body)
    code = getattr(error, "code", None)
    if isinstance(body, dict):
        code = body.get("code") or code or body.get("type")
        if isinstance(body.get("message"), str) and body["message"]:
            message["error_message"] = body["message"]
    if isinstance(code, str) and code:
        message["error_code"] = code
    return ModelFailure(message, error, partial)


class OpenAIChatModel:
    def __init__(self, client, model_name, *, tool_definitions=None, stream=False):
        self.client = client
        self.model_name = model_name
        self.tool_definitions = tool_definitions
        self.stream = stream

    async def __call__(
        self, messages, *, on_text_delta: Callable[[str], None] | None = None, allow_tools: bool = True,
        request_options: dict | None = None,
    ):
        request = {"model": self.model_name, **(request_options or {})}

        if allow_tools and self.tool_definitions:
            request["tools"] = [
                {
                    "type": "function",
                    "function": definition,
                }
                for definition in self.tool_definitions
            ]
        stream = self.stream or on_text_delta is not None
        if stream:
            request["stream"] = True
            request["stream_options"] = {"include_usage": True}
        try:
            request["messages"] = [encode_message(message) for message in messages]
            response = await self.client.chat.completions.create(**request)
        except Exception as e:
            return build_model_error(e, text="", usage=None)
        if stream:
            return await collect_text_stream(response, on_text_delta=on_text_delta)
        choice = response.choices[0]
        stop_reason = choice.finish_reason
        if stop_reason == "tool_calls":
            stop_reason = "tool_use"
        content = []
        if choice.message.content:
            content.append({"type": "text", "text": choice.message.content})
        for call in choice.message.tool_calls or []:
            content.append(_decode_tool_call(
                call.id, call.function.name, call.function.arguments, truncated=stop_reason == "length",
            ))

        return build_assistant_message(content, stop_reason, getattr(response, "usage", None))


async def collect_text_stream(response, *, on_text_delta: Callable[[str], None] | None = None):
    parts: list[str] = []
    finish_reason = None
    tool_calls_buffer: dict[int, dict] = {}
    usage = None

    # 只将读取响应时的异常转成模型错误，输出回调的异常交给调用方。
    chunks = aiter(response)
    while True:
        try:
            chunk = await anext(chunks)
        except StopAsyncIteration:
            break
        except Exception as error:
            return build_model_error(error, text="".join(parts), usage=usage, partial=bool(tool_calls_buffer))

        chunk_usage = getattr(chunk, "usage", None)
        if chunk_usage:
            usage = chunk_usage
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.delta.content:
            parts.append(choice.delta.content)
            if on_text_delta is not None:
                on_text_delta(choice.delta.content)
        if choice.finish_reason is not None:
            finish_reason = choice.finish_reason
        if choice.delta.tool_calls:
            for call in choice.delta.tool_calls:
                index = call.index
                if index not in tool_calls_buffer:
                    tool_calls_buffer[index] = {
                        "id": call.id,
                        "name": None,
                        "arguments": ""
                    }
                if call.function is None:
                    continue
                data = tool_calls_buffer[index]
                if call.function.name:
                    data["name"] = call.function.name
                fragment = call.function.arguments
                if fragment is not None and data["arguments"] is not None:
                    # 非字符串片段使整次调用无效，不能跳过它再把前后片段拼成可执行参数。
                    if isinstance(fragment, str):
                        data["arguments"] += fragment
                    else:
                        data["arguments"] = None

    content: list[dict] = [{"type": "text", "text": "".join(parts)}] if parts else []
    for idx in sorted(tool_calls_buffer.keys()):
        data = tool_calls_buffer[idx]
        content.append(_decode_tool_call(
            data["id"], data["name"], data["arguments"], truncated=finish_reason == "length",
        ))
    stop_reason = "tool_use" if finish_reason == "tool_calls" else finish_reason
    return build_assistant_message(content, stop_reason, usage)


def encode_message(message: object) -> dict:
    checked = validate_message(message)
    role = checked["role"]
    blocks = checked["content"]
    if role == "user" and any(block["type"] == "image" for block in blocks):
        return {"role": role, "content": _encode_multimodal_content(blocks)}

    text = "".join(block["text"] for block in blocks if block["type"] == "text")
    if checked["role"] == "tool_result":
        return {
            "role": "tool",
            "tool_call_id": checked["tool_call_id"],
            "content": text,
        }
    encoded: dict = {"role": role, "content": text}
    calls = [block for block in blocks if block["type"] == "tool_call"]
    if calls:
        encoded["content"] = text or None
        encoded["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call["arguments"]),
                }
            }
            for call in calls
        ]
    return encoded


def _encode_multimodal_content(blocks):
    """按原始顺序保留文本，将内部图片块转换成 Chat Completions 的数据 URL。"""
    parts = []
    for block in blocks:
        if block["type"] == "text":
            if block["text"]:
                parts.append({"type": "text", "text": block["text"]})
        elif block["type"] == "image":
            mime_type = block["mime_type"]
            data = block["data"]
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{data}"},
            })
    return parts


def build_assistant_message(content, stop_reason, usage=None):
    message = {
        "role": "assistant",
        "content": content,
        "stop_reason": stop_reason,
    }
    if usage is not None:
        message["usage"] = {
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        }
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None)
        reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None)
        if cached:
            message["usage"]["cache_read_tokens"] = cached
        if reasoning:
            message["usage"]["reasoning_tokens"] = reasoning
        if getattr(usage, "cost_usd", None) is not None:
            message["usage"]["cost_usd"] = usage.cost_usd
    return message
