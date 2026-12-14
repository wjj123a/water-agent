"""除 Chat Completions 之外的 Pi 对话协议。传输层仅交付原生事件字典。"""

from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from typing import Protocol

from water_agent.ai.messages import validate_message
from water_agent.ai.models import ModelSpec, require_image_input
from water_agent.ai.providers import anthropic, bedrock, google, interactions, mistral, pi_messages
from water_agent.ai.providers import openai_responses as responses
from water_agent.ai.providers.base import Reply, check_error


class Codec(Protocol):
    def encode(self, spec: ModelSpec, messages: list[dict], tools: list[dict], stream: bool) -> dict: ...
    def feed(self, reply: Reply, event: dict) -> None: ...


CODECS: dict[str, Codec] = {
    "openai-responses": responses, "azure-openai-responses": responses, "openai-codex-responses": responses,
    "anthropic-messages": anthropic, "bedrock-converse-stream": bedrock,
    "google-generative-ai": google, "google-vertex": google, "google-interactions": interactions,
    "mistral-conversations": mistral, "pi-messages": pi_messages,
}
STREAM_ONLY = {"openai-codex-responses", "google-interactions", "pi-messages"}
Transport = Callable[[dict, bool], AsyncGenerator[dict, None]]


class ProtocolModel:
    def __init__(self, spec: ModelSpec, send: Transport, *, tool_definitions: list[dict] | None = None):
        self.spec = spec
        self.send = send
        self.codec = CODECS[spec.api]
        self.tools = tool_definitions or []

    async def __call__(
        self, messages: list[dict], *, on_text_delta: Callable[[str], None] | None = None, allow_tools: bool = True,
        request_options: dict | None = None,
    ) -> dict:
        reply = Reply(self.spec)
        stream = on_text_delta is not None or self.spec.api in STREAM_ONLY
        try:
            for message in messages:
                validate_message(message)
                if any(b["type"] == "image" for b in message["content"]):
                    require_image_input(self.spec.model_id, self.spec.input_types)
            payload = self.codec.encode(self.spec, messages, self.tools if allow_tools else [], stream)
            if request_options:
                payload.update(request_options)
            events = self.send(payload, stream)
        except Exception as error:
            return reply.failure(error)

        # 观察者异常和取消向上传递，网络与协议错误只转换为模型错误。
        async with aclosing(events) as source:
            while True:
                try:
                    event = await anext(source)
                except StopAsyncIteration:
                    break
                except Exception as error:
                    return reply.failure(error)
                try:
                    check_error(event)
                    self.codec.feed(reply, event)
                except Exception as error:
                    return reply.failure(error)
                if on_text_delta is not None:
                    for delta in reply.deltas:
                        on_text_delta(delta)
                reply.deltas.clear()
        try:
            return reply.finish()
        except Exception as error:
            return reply.failure(error)
