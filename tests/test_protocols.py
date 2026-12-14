import asyncio
import json
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock

from water_agent import ModelSpec
from water_agent.agent.loop import run_agent
from water_agent.providers.protocols import ProtocolModel


PROTOCOLS = {
    "openai-responses": "openai", "azure-openai-responses": "azure", "openai-codex-responses": "openai-codex",
    "anthropic-messages": "anthropic", "bedrock-converse-stream": "amazon-bedrock",
    "google-generative-ai": "google", "google-vertex": "google-vertex", "google-interactions": "google-ai-ultra",
    "mistral-conversations": "mistral", "pi-messages": "radius",
}
TOOLS = [{"name": "read", "description": "读取", "parameters": {"type": "object",
          "properties": {"path": {"type": "string"}}, "required": ["path"]}}]
HISTORY = [{"role": "system", "content": [{"type": "text", "text": "简短回答"}]},
           {"role": "user", "content": [{"type": "text", "text": "读取颜色"},
                                       {"type": "image", "mime_type": "image/png", "data": "YWJj"}]}]
CALL_ID = "abcdef123"
ARGS = '{"path":"a.txt"}'
USAGE = {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}


def frames(api, tool, raw=ARGS):
    """原生流事件样例。工具参数在允许增量的协议中拆成两块。"""
    if api.endswith("-responses"):
        if tool:
            item = {"type": "function_call", "name": "read", "call_id": CALL_ID, "id": "fc_1", "arguments": ""}
            yield {"type": "response.output_item.added", "output_index": 0, "item": item}
            for piece in (raw[:4], raw[4:]):
                yield {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": piece}
            yield {"type": "response.output_item.done", "output_index": 0, "item": {**item, "arguments": raw}}
            output = [{**item, "arguments": raw}]
        else:
            for char in "蓝色":
                yield {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": char}
            output = [{"type": "message", "content": [{"type": "output_text", "text": "蓝色"}]}]
        yield {"type": "response.completed", "response": {"status": "completed", "output": output, "usage": USAGE}}
    elif api == "anthropic-messages":
        yield {"type": "message_start", "message": {"usage": {"input_tokens": 8, "output_tokens": 0}}}
        start = {"type": "tool_use", "id": CALL_ID, "name": "read", "input": {}} if tool else {"type": "text", "text": ""}
        yield {"type": "content_block_start", "index": 0, "content_block": start}
        for part in (raw[:4], raw[4:]) if tool else "蓝色":
            delta = {"type": "input_json_delta", "partial_json": part} if tool else {"type": "text_delta", "text": part}
            yield {"type": "content_block_delta", "index": 0, "delta": delta}
        yield {"type": "content_block_stop", "index": 0}
        yield {"type": "message_delta", "delta": {"stop_reason": "tool_use" if tool else "end_turn"},
               "usage": {"output_tokens": 2}}
        yield {"type": "message_stop"}
    elif api == "bedrock-converse-stream":
        if tool:
            yield {"contentBlockStart": {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": CALL_ID, "name": "read"}}}}
        for part in (raw[:4], raw[4:]) if tool else "蓝色":
            delta = {"toolUse": {"input": part}} if tool else {"text": part}
            yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": delta}}
        yield {"messageStop": {"stopReason": "tool_use" if tool else "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 8, "outputTokens": 2, "totalTokens": 10}}}
    elif api in ("google-generative-ai", "google-vertex"):
        if tool:
            parts = [{"functionCall": {"id": CALL_ID, "name": "read", "args": json.loads(raw)}, "thoughtSignature": "c2ln"}]
        else:
            yield {"candidates": [{"content": {"parts": [{"thought": True, "text": "不可见"}, {"text": "蓝"}]}}]}
            parts = [{"text": "色"}]
        yield {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}],
               "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": 10}}
    elif api == "google-interactions":
        step = {"type": "function_call", "id": CALL_ID, "name": "read"} if tool else {"type": "model_output"}
        yield {"event_type": "step.start", "step": step, "index": 0}
        for part in (raw[:4], raw[4:]) if tool else "蓝色":
            delta = {"type": "arguments_delta", "arguments": part} if tool else {"type": "text", "text": part}
            yield {"event_type": "step.delta", "delta": delta, "index": 0}
        yield {"event_type": "step.stop", "index": 0}
        yield {"event_type": "interaction.completed", "interaction": {
            "status": "requires_action" if tool else "completed",
            "usage": {"total_input_tokens": 8, "total_output_tokens": 2, "total_tokens": 10}}}
    elif api == "mistral-conversations":
        for i, part in enumerate((raw[:4], raw[4:]) if tool else "蓝色"):
            fn = {"name": "read", "arguments": part} if i == 0 else {"arguments": part}
            delta = {"tool_calls": [{"index": 0, "id": CALL_ID, "function": fn}]} if tool else {"content": part}
            yield {"choices": [{"delta": delta, "finish_reason": None}]}
        yield {"choices": [{"delta": {}, "finish_reason": "tool_calls" if tool else "stop"}],
               "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}}
    else:
        if tool:
            yield {"type": "toolcall_start", "contentIndex": 0, "id": CALL_ID, "toolName": "read"}
            yield {"type": "toolcall_delta", "contentIndex": 0, "delta": raw}
            yield {"type": "toolcall_end", "contentIndex": 0, "toolCall": {
                "type": "toolCall", "id": CALL_ID, "name": "read", "arguments": json.loads(raw)}}
        else:
            for char in "蓝色":
                yield {"type": "text_delta", "contentIndex": 0, "delta": char}
            yield {"type": "text_end", "contentIndex": 0, "content": "蓝色"}
        yield {"type": "done", "reason": "toolUse" if tool else "stop", "usage": {"input": 8, "output": 2, "totalTokens": 10}}


def adapter(api, send):
    spec = ModelSpec(PROTOCOLS[api], "gemini-3-test", api, ("text", "image"), 8192, 1024)
    return ProtocolModel(spec, send, tool_definitions=TOOLS)


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_responses_replay_keeps_encrypted_item_id_only_for_the_same_model(self):
        requests = []
        signed = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"}

        async def send(payload, stream):
            requests.append(payload)
            yield {"status": "completed", "output": [
                {**signed, "content": [{"type": "reasoning_text", "text": "never store"}]},
                {"type": "message", "content": [{"type": "output_text", "text": "蓝色"}]}]}

        model = adapter("openai-responses", send)
        answer = await model(HISTORY)
        self.assertNotIn("never store", str(answer))
        await model([*HISTORY, answer])
        self.assertEqual(requests[1]["input"][-2], signed)
        other = ProtocolModel(ModelSpec("openai", "another", "openai-responses"), send)
        await other([answer])
        self.assertNotIn("opaque", str(requests[-1]))

    async def test_nonstreaming_and_stream_only_protocols_return_one_complete_reply(self):
        for api in PROTOCOLS:
            with self.subTest(api=api):
                modes = []

                async def send(payload, stream):
                    modes.append(stream)
                    if stream:
                        for event in frames(api, False):
                            yield event
                    elif api.endswith("-responses"):
                        yield list(frames(api, False))[-1]["response"]
                    elif api == "anthropic-messages":
                        yield {"type": "message", "stop_reason": "end_turn", "content": [{"type": "text", "text": "蓝色"}],
                               "usage": {"input_tokens": 5, "cache_read_input_tokens": 3, "output_tokens": 2}}
                    elif api == "bedrock-converse-stream":
                        yield {"output": {"message": {"content": [{"text": "蓝色"}]}}, "stopReason": "end_turn",
                               "usage": {"inputTokens": 8, "outputTokens": 2, "totalTokens": 10}}
                    elif api == "mistral-conversations":
                        yield {"choices": [{"message": {"content": [{"type": "text", "text": "蓝色"}]}, "finish_reason": "stop"}],
                               "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}}
                    else:
                        yield {"candidates": [{"content": {"parts": [{"text": "蓝色"}]}, "finishReason": "STOP"}],
                               "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": 10}}

                reply = await adapter(api, send)(HISTORY)
                self.assertEqual(modes, [api in ("openai-codex-responses", "google-interactions", "pi-messages")])
                usage = {**USAGE, "cache_read_tokens": 3} if api == "anthropic-messages" else USAGE
                self.assertEqual(reply, {"role": "assistant", "stop_reason": "stop",
                                        "content": [{"type": "text", "text": "蓝色"}], "usage": usage})

    async def test_truncated_calls_cannot_execute_in_any_protocol(self):
        for api in PROTOCOLS:
            with self.subTest(api=api):
                packets = list(frames(api, True))
                if api.endswith("-responses"):
                    packets[-1]["type"] = "response.incomplete"
                    packets[-1]["response"]["status"] = "incomplete"
                elif api == "anthropic-messages":
                    packets[-2]["delta"]["stop_reason"] = "max_tokens"
                elif api == "bedrock-converse-stream":
                    packets[-2]["messageStop"]["stopReason"] = "max_tokens"
                elif api == "mistral-conversations":
                    packets[-1]["choices"][0]["finish_reason"] = "model_length"
                elif api == "pi-messages":
                    packets[-1]["reason"] = "length"
                elif api == "google-interactions":
                    packets[-1]["interaction"]["status"] = "incomplete"
                else:
                    packets[-1]["candidates"][0]["finishReason"] = "MAX_TOKENS"
                scripts = iter([packets, list(frames(api, False))])

                async def send(payload, stream):
                    for event in next(scripts):
                        yield event

                read = AsyncMock()
                history = await run_agent(HISTORY, adapter(api, send), {"read": read}, on_event=lambda _: None)
                self.assertEqual(history[2]["stop_reason"], "length")
                self.assertTrue(history[3]["is_error"])
                self.assertEqual(history[3]["tool_call_id"], CALL_ID)
                read.assert_not_awaited()

    async def test_provider_errors_preserve_machine_code_and_do_not_execute_partial_call(self):
        for event in [
            {"type": "error", "code": "context_length_exceeded", "message": "too long"},
            {"type": "response.failed", "response": {"status": "failed", "error": {
                "code": "context_length_exceeded", "message": "too long"}}},
        ]:
            async def send(payload, stream):
                yield next(frames("openai-responses", True))
                yield event

            reply = await adapter("openai-responses", send)(HISTORY, on_text_delta=lambda _: None)
            self.assertEqual(reply["stop_reason"], "error")
            self.assertEqual(reply["error_code"], "context_length_exceeded")
            self.assertEqual(reply["content"], [])

    async def test_gemini_without_wire_id_generates_a_unique_internal_id_for_each_call(self):
        requests = []
        async def send(payload, stream):
            requests.append(payload)
            if len(requests) == 1:
                yield {"candidates": [{"finishReason": "STOP", "content": {"parts": [
                    {"functionCall": {"name": "read", "args": {"path": path}}} for path in ("a", "b")
                ]}}]}
            else:
                yield {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}]}

        read = AsyncMock(return_value=[{"type": "text", "text": "done"}])
        history = await run_agent(HISTORY, adapter("google-generative-ai", send), {"read": read})
        self.assertEqual(read.await_count, 2)
        self.assertNotEqual(history[3]["tool_call_id"], history[4]["tool_call_id"])
        self.assertEqual(len(requests[-1]["contents"][-1]["parts"]), 2)
        calls, results = requests[-1]["contents"][-2:]
        for i in range(2):
            self.assertEqual(calls["parts"][i]["functionCall"]["id"], history[3+i]["tool_call_id"])
            self.assertEqual(results["parts"][i]["functionResponse"]["id"], history[3+i]["tool_call_id"])

    async def test_anthropic_does_not_dispatch_a_call_before_message_stop(self):
        async def send(payload, stream):
            for frame in list(frames("anthropic-messages", True))[:-1]:
                yield frame

        reply = await adapter("anthropic-messages", send)(HISTORY, on_text_delta=lambda _: None)
        self.assertEqual(reply["stop_reason"], "error")
        self.assertEqual(reply["content"], [])

    async def test_all_stream_tool_roundtrips_and_usage(self):
        for api in PROTOCOLS:
            with self.subTest(api=api):
                requests, events = [], []

                async def send(payload, stream):
                    requests.append(deepcopy(payload))
                    for frame in frames(api, len(requests) == 1):
                        yield frame

                read = AsyncMock(return_value=[{"type": "text", "text": "文件内容"}])
                history = await run_agent(HISTORY, adapter(api, send), {"read": read}, on_event=events.append)
                self.assertEqual(len(requests), 2, history[-1])
                read.assert_awaited_once_with(path="a.txt")
                self.assertEqual(history[2]["stop_reason"], "tool_use")
                self.assertEqual(history[3]["tool_call_id"], CALL_ID)
                self.assertEqual(history[-1], {"role": "assistant", "stop_reason": "stop",
                                             "content": [{"type": "text", "text": "蓝色"}], "usage": USAGE})
                self.assertEqual([e["delta"] for e in events if e["type"] == "text_delta"], ["蓝", "色"])
                first, second = map(str, requests)
                for word in ("简短回答", "读取颜色", "read", "读取"):
                    self.assertIn(word, first)
                self.assertIn("abc" if api == "bedrock-converse-stream" else "YWJj", first)
                for word in ("文件内容", CALL_ID, "a.txt"):
                    self.assertIn(word, second)
                if api in ("google-generative-ai", "google-vertex"):
                    self.assertIn("c2ln", second)
                if api.endswith("-responses"):
                    self.assertEqual(requests[1]["input"][-1], {"type": "function_call_output",
                                                               "call_id": CALL_ID, "output": "文件内容"})

    async def test_disabled_tools_and_cancelled_transport(self):
        for api in PROTOCOLS:
            with self.subTest(api=api):
                requests = []

                async def send(payload, stream):
                    requests.append(payload)
                    raise asyncio.CancelledError()
                    yield

                with self.assertRaises(asyncio.CancelledError):
                    await adapter(api, send)(HISTORY, allow_tools=False)
                self.assertNotIn("read", str(requests))

    async def test_midstream_failure_preserves_text_and_never_executes_partial_tools(self):
        for api in PROTOCOLS:
            with self.subTest(api=api):
                async def send(payload, stream):
                    for frame in frames(api, False):
                        yield frame
                        if seen:
                            raise ConnectionError("offline")

                seen = []
                reply = await adapter(api, send)(HISTORY, on_text_delta=seen.append)
                self.assertEqual(reply["stop_reason"], "error")
                self.assertEqual(reply["content"], [{"type": "text", "text": "蓝"}])
                self.assertEqual(seen, ["蓝"])

    async def test_bad_arguments_are_local_errors_and_missing_terminal_is_not_success(self):
        for api in PROTOCOLS:
            if api in ("google-generative-ai", "google-vertex", "pi-messages"):
                continue
            with self.subTest(api=api):
                async def send(payload, stream):
                    for frame in frames(api, True, '{"path":'):
                        yield frame

                reply = await adapter(api, send)(HISTORY, on_text_delta=lambda _: None)
                self.assertIn("arguments_error", reply["content"][0])
                self.assertEqual(reply["content"][0]["id"], CALL_ID)

                async def broken(payload, stream):
                    yield next(frames(api, True))

                failed = await adapter(api, broken)(HISTORY, on_text_delta=lambda _: None)
                self.assertEqual(failed["stop_reason"], "error")
                self.assertEqual(failed["content"], [])
