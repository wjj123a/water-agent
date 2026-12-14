import asyncio
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

import httpx
from openai import AsyncOpenAI

from water_agent import ModelSpec, create_agent
from water_agent.app import create_session
from water_agent.providers.protocols import ProtocolModel
from water_agent.providers.protocols.transport import http_transport, openai_transport
from water_agent.providers.protocols.transport import BedrockTransport


USER = [{"role": "user", "content": [{"type": "text", "text": "你好"}]}]
ANSWER = {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "你好"}]}]}
ENV = {
    "AZURE_OPENAI_ENDPOINT": "https://demo.openai.azure.com", "AZURE_OPENAI_API_KEY": "azure-test",
    "OPENAI_CODEX_ACCESS_TOKEN": "codex-test", "OPENAI_CODEX_ACCOUNT_ID": "account",
    "ANTHROPIC_API_KEY": "anthropic-test", "MISTRAL_API_KEY": "mistral-test", "GEMINI_API_KEY": "google-test",
    "GOOGLE_CLOUD_PROJECT": "example", "GOOGLE_CLOUD_LOCATION": "global", "GOOGLE_CLOUD_ACCESS_TOKEN": "vertex-test",
    "GOOGLE_AI_ULTRA_ACCESS_TOKEN": "interactions-test", "PI_MESSAGES_BASE_URL": "https://pi.invalid/v1",
    "PI_MESSAGES_API_KEY": "pi-test", "OPENAI_API_KEY": "openai-test",
}


class TransportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, ENV, clear=True))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.root))

    async def test_openai_responses_uses_the_existing_client_and_releases_it(self):
        client = Mock(close=AsyncMock())
        client.responses.create = AsyncMock(return_value=ANSWER)
        factory = Mock(return_value=client)
        models = {"r": ModelSpec("openai", "demo", "openai-responses")}
        async with create_agent("r", cwd=self.root, client_factory=factory, models=models, persist=False) as agent:
            self.assertEqual((await agent.prompt("你好", stream=False)).text, "你好")
        client.close.assert_awaited_once()
        data = client.responses.create.await_args.kwargs
        self.assertFalse(data["stream"])
        self.assertEqual(data["input"][0]["content"][0]["text"], "你好")
        self.assertNotIn("tools", data)

    async def test_responses_sdk_round_trip_with_tool_and_assistant_history(self):
        (self.root / "demo.txt").write_text("蓝色", encoding="utf-8")
        requests = []
        call = {"type": "function_call", "id": "fc_1", "call_id": "abcdef123", "name": "read",
                "arguments": '{"path":"demo.txt"}', "status": "completed"}
        answer = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                  "content": [{"type": "output_text", "text": "蓝色", "annotations": []}]}

        def handler(request):
            requests.append(json.loads(request.content))
            item = call if len(requests) == 1 else answer
            events = [{"type": "response.output_item.added", "output_index": 0,
                       "item": {**call, "arguments": ""}}] if item is call else [
                {"type": "response.output_text.delta", "output_index": 0, "delta": char} for char in "蓝色"]
            events.extend([{"type": "response.output_item.done", "output_index": 0, "item": item},
                           {"type": "response.completed", "response": {"status": "completed", "output": [item]}}])
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text="".join(f"data: {json.dumps(event)}\n\n" for event in events))

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        models = {"r": ModelSpec("openai", "demo", "openai-responses")}
        def factory(**options):
            return AsyncOpenAI(http_client=http, base_url="https://mock.invalid/v1", **options)

        async with create_agent("r", cwd=self.root, enabled_tools=["read"], persist=False,
                                client_factory=factory, models=models) as agent:
            events = []
            agent.subscribe(events.append)
            self.assertEqual((await agent.prompt("读文件", stream=True)).text, "蓝色")
            self.assertEqual(sum(e["type"] == "text_delta" for e in events), 2)
            self.assertEqual((await agent.prompt("重复一遍", stream=True)).text, "蓝色")
        self.assertTrue(http.is_closed)
        self.assertEqual(len(requests), 3)
        replayed, output = requests[1]["input"][-2:]
        self.assertEqual(replayed["call_id"], "abcdef123")
        self.assertEqual(replayed["id"], "fc_1")
        self.assertEqual(output["type"], "function_call_output")
        self.assertEqual(output["call_id"], "abcdef123")
        self.assertIn("蓝色", output["output"])
        self.assertEqual(requests[2]["input"][-2], answer)

    async def test_http_endpoints_headers_event_framing_and_isolation(self):
        cases = [
            ("azure", "azure-openai-responses", "/openai/v1/responses", "api-key", "azure-test"),
            ("openai-codex", "openai-codex-responses", "/backend-api/codex/responses", "authorization", "Bearer codex-test"),
            ("anthropic", "anthropic-messages", "/v1/messages", "x-api-key", "anthropic-test"),
            ("mistral", "mistral-conversations", "/v1/chat/completions", "authorization", "Bearer mistral-test"),
            ("google", "google-generative-ai", "/v1beta/models/demo:streamGenerateContent", "x-goog-api-key", "google-test"),
            ("google-vertex", "google-vertex", "/v1/projects/example/locations/global/publishers/google/models/demo:streamGenerateContent",
             "authorization", "Bearer vertex-test"),
            ("google-ai-ultra", "google-interactions", "/v1beta/interactions:createPerUserQuota", "authorization", "Bearer interactions-test"),
            ("pi", "pi-messages", "/v1/messages", "authorization", "Bearer pi-test"),
        ]
        for provider, api, path, header, value in cases:
            with self.subTest(api=api):
                requests = []

                def endpoint(request):
                    requests.append(request)
                    body = ': heartbeat\r\nevent: text_delta\r\ndata: {"delta":\r\ndata: "蓝色"}\r\n\r\ndata: [DONE]\n\n'
                    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

                async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint)) as client:
                    send = http_transport(ModelSpec(provider, "demo", api), client)
                    self.assertEqual([e async for e in send({"demo": 1}, True)], [{"type": "text_delta", "delta": "蓝色"}])
                req, = requests
                self.assertEqual(req.url.path, path)
                self.assertEqual(req.headers[header], value)
                self.assertNotIn("openai-test", str(req.headers.raw))
                self.assertEqual(json.loads(req.content), {"demo": 1})
                if provider == "openai-codex":
                    self.assertEqual(req.headers["chatgpt-account-id"], "account")

    async def test_missing_key_or_incompatible_pair_never_reuses_another_provider(self):
        factory = Mock()
        with patch.dict(os.environ, {"OPENAI_API_KEY": "not-for-anthropic"}, clear=True):
            for provider in ("anthropic", "openai"):
                with self.subTest(provider=provider), self.assertRaises((ValueError, RuntimeError)):
                    async with create_session("a", models={"a": ModelSpec(provider, "demo", "anthropic-messages")},
                                              client_factory=factory):
                        self.fail("应在创建会话前拒绝错误凭据或提供方")
        factory.assert_not_called()

    async def test_http_error_is_sanitized_and_preserves_overflow_code(self):
        def endpoint(request):
            return httpx.Response(400, json={"error": {"code": "context_length_exceeded",
                                                       "message": "input too long anthropic-test"}})
        spec = ModelSpec("anthropic", "demo", "anthropic-messages")
        async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint)) as client:
            reply = await ProtocolModel(spec, http_transport(spec, client))(USER)
        self.assertEqual(reply["stop_reason"], "error")
        self.assertEqual(reply["error_code"], "context_length_exceeded")
        self.assertNotIn("anthropic-test", str(reply))

    async def test_sse_error_never_persists_echoed_credentials(self):
        def endpoint(request):
            event = {"type": "error", "error": {"type": "invalid_request_error", "message": "bad anthropic-test"}}
            return httpx.Response(200, text=f"data: {json.dumps(event)}\n\n")
        spec = ModelSpec("anthropic", "demo", "anthropic-messages")
        async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint)) as client:
            reply = await ProtocolModel(spec, http_transport(spec, client))(USER, on_text_delta=lambda _: None)
        self.assertEqual(reply["error_code"], "invalid_request_error")
        self.assertNotIn("anthropic-test", str(reply))

    async def test_switching_alias_reuses_connection_with_new_image_support(self):
        client = Mock(close=AsyncMock())
        client.responses.create = AsyncMock(return_value=ANSWER)
        factory = Mock(return_value=client)
        models = {"text": ModelSpec("openai", "demo", "openai-responses"),
                  "vision": ModelSpec("openai", "demo", "openai-responses", ("text", "image"))}
        async with create_session("text", cwd=self.root, client_factory=factory, models=models) as session:
            session.set_model("vision")
            history = await session.prompt("看图", images=[{"type": "image", "mime_type": "image/png", "data": "YWJj"}])
            self.assertEqual(history[-1]["stop_reason"], "stop")
        factory.assert_called_once()
        self.assertEqual(client.responses.create.await_args.kwargs["input"][-1]["content"][-1]["type"], "input_image")

    async def test_callback_failure_closes_openai_stream_and_propagates(self):
        closed = asyncio.Event()

        async def stream():
            try:
                yield {"type": "response.output_text.delta", "delta": "片段"}
            finally:
                closed.set()

        client = Mock()
        client.responses.create = AsyncMock(return_value=stream())
        model = ProtocolModel(ModelSpec("openai", "demo", "openai-responses"), openai_transport(client))
        with self.assertRaisesRegex(OSError, "输出中断"):
            await model(USER, on_text_delta=Mock(side_effect=OSError("输出中断")))
        self.assertTrue(closed.is_set())

    async def test_bedrock_stream_uses_native_request_and_closes_both_resources(self):
        from botocore.session import get_session
        from botocore.validate import validate_parameters

        events = [{"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "你好"}}},
                  {"messageStop": {"stopReason": "end_turn"}}]
        body = Mock()
        body.__iter__ = Mock(return_value=iter(events))
        client = Mock()
        client.converse_stream.return_value = {"stream": body}
        spec = ModelSpec("amazon-bedrock", "test.model", "bedrock-converse-stream", ("text", "image"))
        with patch.object(BedrockTransport, "_client", return_value=client):
            async with create_session("aws", models={"aws": spec}, client_factory=Mock(), cwd=self.root,
                                      enabled_tools=["read"], system_prompt="规则") as session:
                history = await session.prompt("你好", images=[{"type": "image", "mime_type": "image/png", "data": "YWJj"}],
                                               on_event=lambda _: None)
        self.assertEqual(history[-1]["content"][0]["text"], "你好")
        shape = get_session().get_service_model("bedrock-runtime").operation_model("ConverseStream").input_shape
        validate_parameters(client.converse_stream.call_args.kwargs, shape)
        body.close.assert_called_once()
        client.close.assert_called_once()

    async def test_sdk_custom_protocol_is_closed_and_never_uses_openai_credentials(self):
        received = []
        def endpoint(request):
            received.append(json.loads(request.content))
            return httpx.Response(200, json={"type": "message", "stop_reason": "end_turn",
                                            "content": [{"type": "text", "text": "ok"}]})

        http = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
        factory = Mock()
        with patch("water_agent.providers.protocols.transport.httpx.AsyncClient", return_value=http):
            async with create_agent("anthropic::demo", cwd=self.root, persist=False, client_factory=factory) as agent:
                self.assertEqual((await agent.prompt("你好", stream=False)).text, "ok")
                self.assertEqual(agent.model_spec.api, "anthropic-messages")
        self.assertTrue(http.is_closed)
        self.assertEqual(received[0]["model"], "demo")
        self.assertGreater(received[0]["max_tokens"], 0)
        factory.assert_not_called()
