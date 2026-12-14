import asyncio
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import httpx
from openai import AsyncOpenAI

from water_agent import ModelOptions, ModelSpec, RetryPolicy, create_agent
from water_agent.ai.options import wire_options
from water_agent.ai.providers import ProtocolModel
from water_agent.ai.providers.openai_chat import build_model_error
from water_agent.coding_agent.core.app import create_session
from water_agent.coding_agent.main import main
from water_agent.coding_agent.modes.interactive import run_interactive
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore
from water_agent.coding_agent.session.usage import UsageStats


class HttpFailure(Exception):
    def __init__(self, status):
        self.status_code = status
        super().__init__("provider unavailable")


def answer(text="ok", usage=None):
    return NS(choices=[NS(message=NS(content=text, tool_calls=[]), finish_reason="stop")], usage=usage)


def model_answer(text="ok", usage=None):
    data = {"role": "assistant", "stop_reason": "stop", "content": [{"type": "text", "text": text}]}
    if usage:
        data["usage"] = usage
    return data


LEVELS = ("off", "low", "medium", "high")
RATES = {"input": 2, "output": 8, "cache_read": 1}


class OptionsTests(unittest.TestCase):
    def test_wire_options_are_protocol_specific_and_defaults_unchanged(self):
        options = ModelOptions(temperature=0.3, top_p=0.8, max_output_tokens=300)
        for api, group, field in [("openai-completions", "", "max_completion_tokens"),
                                  ("openai-responses", "", "max_output_tokens"),
                                  ("azure-openai-responses", "", "max_output_tokens"),
                                  ("mistral-conversations", "", "max_tokens"),
                                  ("google-generative-ai", "generationConfig", "maxOutputTokens"),
                                  ("google-vertex", "generationConfig", "maxOutputTokens"),
                                  ("google-interactions", "generation_config", "max_output_tokens"),
                                  ("bedrock-converse-stream", "inferenceConfig", "maxTokens")]:
            with self.subTest(api=api):
                spec = ModelSpec("test", "demo", api)
                self.assertEqual(wire_options(spec, ModelOptions()), {})
                payload = wire_options(spec, options)
                fields = payload[group] if group else payload
                self.assertEqual(fields[field], 300)
                self.assertEqual(fields["temperature"], 0.3)
                self.assertEqual(fields.get("topP", fields.get("top_p")), 0.8)
        pi = ModelSpec("pi", "demo", "pi-messages", thinking_levels=LEVELS)
        self.assertEqual(wire_options(pi, ModelOptions(thinking="high", max_output_tokens=300)),
                         {"options": {"reasoning": "high", "maxTokens": 300}})

    def test_thinking_levels_and_budget(self):
        spec = ModelSpec("openai", "o", "openai-responses", thinking_levels=LEVELS)
        self.assertEqual(wire_options(spec, ModelOptions(thinking="low", max_output_tokens=512)),
                         {"reasoning": {"effort": "low", "summary": "auto"}, "max_output_tokens": 512})
        claude = ModelSpec("anthropic", "demo", "anthropic-messages", thinking_levels=LEVELS)
        opt = ModelOptions(thinking="low", thinking_budget=1024, max_output_tokens=2048)
        self.assertEqual(wire_options(claude, opt)["thinking"], {"type": "enabled", "budget_tokens": 1024})
        gemini = ModelSpec("google", "gemini-2.5-flash", "google-generative-ai", thinking_levels=LEVELS)
        self.assertEqual(wire_options(gemini, opt)["generationConfig"]["thinkingConfig"]["thinkingBudget"], 1024)
        with self.assertRaises(ValueError):
            wire_options(claude, ModelOptions(thinking="low", thinking_budget=1024, max_output_tokens=1024))
        with self.assertRaises(ValueError):
            wire_options(spec, opt)

    def test_invalid_settings_do_not_silently_pass(self):
        for kwargs in [{"top_p": 1.2}, {"temperature": float("nan")}, {"temperature": -1},
                       {"max_output_tokens": True}, {"thinking": "super"}, {"thinking_budget": 0}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ModelOptions(**kwargs)
        for kwargs in [{"max_retries": -1}, {"base_delay_ms": True}, {"max_delay_ms": -1}]:
            with self.assertRaises(ValueError):
                RetryPolicy(**kwargs)
        with self.assertRaises(ValueError):
            ModelSpec("openai", "demo", "openai-completions", pricing={"input": -1})
        for api, opt in [("openai-codex-responses", ModelOptions(top_p=0.3)),
                         ("openai-completions", ModelOptions(thinking="high")),
                         ("anthropic-messages", ModelOptions(max_output_tokens=1000))]:
            with self.assertRaises(ValueError):
                wire_options(ModelSpec("demo", "demo", api, max_output_tokens=500), opt)

    def test_unknown_price_and_reported_cost_are_distinct(self):
        totals = UsageStats()
        totals.record({"input_tokens": 5, "output_tokens": 2, "total_tokens": 7})
        totals.record({"input_tokens": 2, "output_tokens": 1, "total_tokens": 3, "cost_usd": 0.02},
                      summary=True, retry=True)
        self.assertEqual(totals.unknown_cost_requests, 1)
        self.assertEqual(totals.reported_usd, 0.02)
        self.assertEqual(totals.summary_tokens, 3)
        self.assertEqual(totals.retry_tokens, 3)
        self.assertIn("未知", totals.format())


class SessionRequestTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "fake-only"}, clear=True))
        self.request = AsyncMock()
        self.responses = AsyncMock()
        self.client = NS(close=AsyncMock(), chat=NS(completions=NS(create=self.request)),
                         responses=NS(create=self.responses))
        self.factory = Mock(return_value=self.client)
        self.kw = dict(cwd=self.root, client_factory=self.factory)

    async def test_retry_backoff_cap_events_and_one_answer(self):
        self.request.side_effect = [HttpFailure(429), TimeoutError(), HttpFailure(503), answer()]
        events = []
        async with create_agent("demo", retry=RetryPolicy(base_delay_ms=20, max_delay_ms=35), **self.kw) as agent:
            agent.subscribe(events.append)
            with patch("water_agent.coding_agent.core.model_requests.asyncio.sleep", new_callable=AsyncMock) as sleep:
                result = await agent.prompt("hi", stream=False)
            self.assertEqual([c.args[0] for c in sleep.await_args_list], [0.02, 0.035, 0.035])
            self.assertEqual(agent.usage["requests"], 4)
            self.assertEqual(agent.usage["retries"], 3)
            self.assertEqual(len(agent.messages), 2)
        self.assertEqual(result.text, "ok")
        self.assertEqual([e["attempt"] for e in events if e["type"] == "auto_retry_start"], [1, 2, 3])
        self.assertTrue(next(e for e in events if e["type"] == "auto_retry_end")["success"])

    async def test_no_retry_auth_bad_request_overflow_or_exhausted(self):
        for error, count in [(HttpFailure(401), 1), (HttpFailure(400), 1), (HttpFailure(429), 2),
                             (RuntimeError("context_length_exceeded"), 1)]:
            self.request.reset_mock()
            self.request.side_effect = error
            async with create_agent("demo", persist=False, retry={"max_retries": 1, "base_delay_ms": 0}, **self.kw) as agent:
                self.assertFalse((await agent.prompt("hi", stream=False)).ok)
            self.assertEqual(self.request.await_count, count)

    async def test_cancel_during_backoff_stops_before_next_request(self):
        self.request.side_effect = HttpFailure(503)
        ready = asyncio.Event()
        events = []
        async with create_agent("demo", **self.kw) as agent:
            def observe(event):
                events.append(event)
                if event["type"] == "auto_retry_start":
                    ready.set()
            agent.subscribe(observe)
            task = asyncio.create_task(agent.prompt("hi", stream=False))
            await asyncio.wait_for(ready.wait(), 2)
            await agent.abort()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(self.request.await_count, 1)
            self.assertFalse(next(e for e in events if e["type"] == "auto_retry_end")["success"])

    async def test_partial_text_or_tool_arguments_never_replayed(self):
        for tool in (False, True):
            async def stream():
                calls = [NS(id="call", index=0, function=NS(name="read", arguments="{"))] if tool else []
                yield NS(choices=[NS(delta=NS(content=None if tool else "part", tool_calls=calls), finish_reason=None)])
                raise TimeoutError()
            self.request.reset_mock()
            self.request.return_value = stream()
            async with create_agent("demo", retry={"base_delay_ms": 0}, persist=False, **self.kw) as agent:
                agent.subscribe(lambda e: None)
                self.assertFalse((await agent.prompt("hi")).ok)
            self.assertEqual(self.request.await_count, 1)

    async def test_retry_after_a_tool_does_not_reexecute_it(self):
        call = NS(id="abc", function=NS(name="read", arguments='{"path":"a.txt"}'))
        tool = NS(choices=[NS(message=NS(content=None, tool_calls=[call]), finish_reason="tool_calls")])
        self.request.side_effect = [tool, HttpFailure(503), answer()]
        read = AsyncMock(return_value=[{"type": "text", "text": "file"}])
        async with create_session("demo", retry={"base_delay_ms": 0}, enabled_tools=["read"], **self.kw) as session:
            session.tools["read"] = read
            await session.prompt("hi")
        read.assert_awaited_once()
        self.assertEqual(self.request.await_args_list[1].kwargs, self.request.await_args_list[2].kwargs)

    async def test_sdk_options_switch_summary_and_usage_restore(self):
        models = {"r": ModelSpec("openai", "demo", "openai-responses", thinking_levels=LEVELS, pricing=RATES),
                  "plain": ModelSpec("openai", "plain", "openai-completions")}
        self.responses.return_value = {"status": "completed", "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "公开小结"}],
             "content": [{"type": "reasoning_text", "text": "private"}]},
            {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
                      "input_tokens_details": {"cached_tokens": 40}, "output_tokens_details": {"reasoning_tokens": 4}}}
        self.request.return_value = answer()
        async with create_agent("r", models=models, model_options={"max_output_tokens": 512}, **self.kw) as agent:
            events = []
            agent.subscribe(events.append)
            agent.set_thinking("low")
            await agent.prompt("hi", stream=False, options={"max_output_tokens": 300})
            self.assertEqual(self.responses.await_args.kwargs["max_output_tokens"], 300)
            self.assertEqual(self.responses.await_args.kwargs["reasoning"]["effort"], "low")
            self.assertIn("公开小结", str(events))
            self.assertNotIn("private", str(events))
            self.assertEqual(agent.usage["cache_read_tokens"], 40)
            self.assertEqual(agent.usage["reasoning_tokens"], 4)
            self.assertAlmostEqual(agent.usage["estimated_usd"], 0.00024)
            await agent.set_model("plain")
            with self.assertRaises(ValueError):
                agent.set_thinking("high")
            await agent.prompt("ok", stream=False)
            self.assertNotIn("reasoning_effort", self.request.await_args.kwargs)
            self.assertEqual(self.request.await_args.kwargs["max_completion_tokens"], 512)
            path, expected = agent.session_file, agent.usage
        self.assertNotIn(b"private", path.read_bytes())
        async with create_agent(resume=path, models=models, **self.kw) as agent:
            self.assertEqual(agent.usage, expected)
            await agent.prompt("next", stream=False)
            self.assertEqual(agent.usage["requests"], 3)
            self.assertAlmostEqual(agent.usage["estimated_usd"], 0.00024)

    async def test_interactive_thinking_and_usage_are_local(self):
        models = {"r": ModelSpec("openai", "demo", "openai-responses", thinking_levels=LEVELS)}
        lines = AsyncMock(side_effect=["/thinking low", "/thinking", "/usage", "/exit"])
        output = []
        async with create_session("r", models=models, **self.kw) as session:
            await run_interactive(session, read_line=lines, write_line=output.append)
            self.assertFalse(session.messages)
            self.assertEqual(session.model_options.thinking, "low")
        self.assertIn("low", str(output))
        self.assertIn("请求", str(output))

    async def test_cli_overrides_settings_and_zero_disables_retries(self):
        directory = self.root / ".water_agent"
        directory.mkdir()
        (directory / "settings.json").write_text(json.dumps({"model_name": "demo",
            "model_options": {"max_output_tokens": 123, "temperature": 0.6}, "retry": {"max_retries": 2}}))
        self.request.return_value = answer()
        with patch.object(sys, "stdin", io.StringIO()), redirect_stdout(io.StringIO()):
            status = await asyncio.to_thread(main, ["--cwd", str(self.root), "--no-tools", "--no-session",
                "--temperature", "0", "--max-retries", "0", "-nc", "hi"], client_factory=self.factory)
        self.assertEqual(status, 0)
        self.assertEqual(self.request.await_args.kwargs["temperature"], 0)
        self.assertEqual(self.request.await_args.kwargs["max_completion_tokens"], 123)

    async def test_real_sdk_retries_only_once_and_respects_server_wait(self):
        sent = []
        def handle(request):
            sent.append(request)
            return httpx.Response(429, headers={"Retry-After": "3"},
                                  json={"error": {"code": "rate_limit_exceeded", "message": "busy"}})
        def factory(**kwargs):
            return AsyncOpenAI(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
                               base_url="https://mock.invalid/v1", **kwargs)
        async with create_agent("demo", cwd=self.root, client_factory=factory, persist=False,
                                retry={"max_retries": 1}) as agent:
            with patch("water_agent.coding_agent.core.model_requests.asyncio.sleep", new_callable=AsyncMock) as sleep:
                self.assertFalse((await agent.prompt("hi", stream=False)).ok)
            self.assertEqual(len(sent), 2)
            sleep.assert_awaited_once_with(3)

    async def test_summary_retries_and_usage_survive_reopen_and_reset(self):
        summary = "## 目标\n确认代号\n## 约束与偏好\n无\n## 进展\n已确认\n## 关键决策\n无\n## 下一步\n待命\n## 关键上下文\nABC"
        store = SessionStore.create(self.root / "summary.jsonl", cwd=self.root)
        for text in ("old", "new"):
            store.append_message({"role": "user", "content": [{"type": "text", "text": text}]})
            store.append_message(model_answer("ok", {"total_tokens": 5}))
        model = AsyncMock(side_effect=[build_model_error(TimeoutError()), model_answer(summary, {
            "input_tokens": 30, "output_tokens": 10, "total_tokens": 40})])
        session = AgentSession(model, {}, initial_store=store, retry={"base_delay_ms": 0})
        self.assertIsNotNone(await session.compact(keep_recent_tokens=2))
        restored = AgentSession(model, {}, initial_store=SessionStore.open(store.path))
        self.assertEqual(session.usage_stats, restored.usage_stats)
        self.assertEqual(restored.usage_stats.requests, 4)
        self.assertEqual(restored.usage_stats.summary_requests, 2)
        self.assertEqual(restored.usage_stats.retries, 1)
        self.assertEqual(restored.usage_stats.summary_tokens, 40)
        self.assertEqual(restored.usage_stats.total_tokens, 50)
        restored.reset()
        self.assertEqual(restored.usage_stats.requests, 0)

    async def test_disabled_and_default_network_retry(self):
        self.request.side_effect = [ConnectionError("offline"), answer()]
        async with create_agent("demo", persist=False, **self.kw) as agent:
            with patch("water_agent.coding_agent.core.model_requests.asyncio.sleep", new_callable=AsyncMock) as sleep:
                result = await agent.prompt("hi", stream=False)
            sleep.assert_awaited_once_with(2)
            self.assertTrue(result.ok)
        self.request.reset_mock()
        self.request.side_effect = ConnectionError("offline")
        async with create_agent("demo", persist=False, retry={"max_retries": 0}, **self.kw) as agent:
            self.assertFalse((await agent.prompt("hi", stream=False)).ok)
            self.request.assert_awaited_once()

    async def test_streamed_public_summary_is_distinct_from_text_and_private_reasoning(self):
        async def send(payload, stream):
            yield {"type": "response.reasoning_text.delta", "delta": "hidden"}
            for delta in ("公开", "摘要"):
                yield {"type": "response.reasoning_summary_text.delta", "output_index": 0,
                       "summary_index": 0, "delta": delta}
            yield {"type": "response.output_text.delta", "output_index": 1, "delta": "结果"}
            yield {"type": "response.completed", "response": {"status": "completed"}}

        seen = []
        spec = ModelSpec("openai", "test", "openai-responses")
        reply = await ProtocolModel(spec, send)([], on_text_delta=seen.append)
        self.assertEqual(reply["reasoning_summary"], "公开摘要")
        self.assertEqual(seen, ["结果"])
        self.assertNotIn("hidden", str(reply))

    async def test_native_http_retry_after_beyond_cap_is_not_shortened(self):
        attempts = []
        def handle(request):
            attempts.append(request)
            return httpx.Response(429, headers={"Retry-After": "20"},
                                  json={"error": {"type": "rate_limit_error", "message": "busy"}})
        os.environ["ANTHROPIC_API_KEY"] = "fake"
        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        with patch("water_agent.coding_agent.models.clients.httpx.AsyncClient", return_value=client):
            async with create_agent("anthropic::demo", retry={"max_delay_ms": 1}, **self.kw) as agent:
                self.assertFalse((await agent.prompt("hi", stream=False)).ok)
        self.assertEqual(len(attempts), 1)

    async def test_cached_usage_includes_cached_input_only_once(self):
        self.request.return_value = answer(usage=NS(prompt_tokens=100, completion_tokens=10, total_tokens=110,
            prompt_tokens_details=NS(cached_tokens=40), completion_tokens_details=NS(reasoning_tokens=2)))
        models = {"demo": ModelSpec("openai", "demo", "openai-completions", pricing=RATES)}
        async with create_agent("demo", models=models, **self.kw) as agent:
            result = await agent.prompt("hello", stream=False)
            self.assertEqual(result.usage["cache_read_tokens"], 40)
            self.assertEqual(agent.usage["total_tokens"], 110)
            self.assertEqual(agent.usage["reasoning_tokens"], 2)
            self.assertAlmostEqual(agent.usage["estimated_usd"], 0.00024)

    async def test_custom_model_timeout_retries_only_before_a_delta(self):
        model = AsyncMock(side_effect=[TimeoutError("interrupted"), model_answer()])
        session = AgentSession(model, {}, retry={"base_delay_ms": 0})
        self.assertEqual((await session.prompt("first"))[-1]["stop_reason"], "stop")
        self.assertEqual(session.usage_stats.retries, 1)
