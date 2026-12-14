import asyncio
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from water_agent import ContextBudget, ContextBudgetExceeded, ModelSpec, create_agent
from water_agent.ai.models import parse_models
from water_agent.ai.registry import ModelRegistry
from water_agent.coding_agent.config.settings import load_settings_file
from water_agent.coding_agent.core.app import create_session, run_prompt
from water_agent.coding_agent.main import main
from water_agent.coding_agent.session.store import SessionStore

SMALL = ModelSpec("openai", "demo-mini", "openai-completions", context_window=4096, max_output_tokens=512)
VISION = ModelSpec("openai", "demo-vision", "openai-completions", ("text", "image"), 8192, 1024)
MODELS = {"small": SMALL, "vision": VISION}
IMAGE = {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="}


class ModelSpecTests(unittest.TestCase):
    def test_protocol_and_provider_are_independent_registry_keys(self):
        registry = ModelRegistry()
        for provider, api in [("openai", "openai-completions"), ("openai", "openai-responses"),
                              ("agnes", "openai-completions")]:
            registry.register(provider, "same", AsyncMock(name=provider + api), api=api, context_window=4096,
                              max_output_tokens=512, input=["image", "text"])
        self.assertIsNot(registry.get_model("openai", "same"), registry.get_model("agnes", "same"))
        self.assertIsNot(registry.get_model("openai", "same"),
                         registry.get_model("openai", "same", api="openai-responses"))
        spec = registry.get_spec("openai", "same", api="openai-responses")
        self.assertEqual(spec, ModelSpec("openai", "same", "openai-responses", ("text", "image"), 4096, 512))
        with self.assertRaises(FrozenInstanceError):
            spec.context_window = 10
        with self.assertRaises(KeyError):
            registry.get_spec("agnes", "same", api="openai-responses")

    def test_invalid_limits_and_capabilities_do_not_replace_registration(self):
        registry = ModelRegistry()
        original = AsyncMock()
        registry.register("openai", "demo", original)
        for options in ({"context_window": True}, {"max_output_tokens": 0}, {"context_window": -1},
                        {"max_output_tokens": 3.5}, {"context_window": 10, "max_output_tokens": 11},
                        {"input": ["video"]}, {"api": " "}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                registry.register("openai", "demo", AsyncMock(), **options)
            self.assertIs(registry.get_model("openai", "demo"), original)

    def test_settings_validate_catalog_and_do_not_echo_unknown_values(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for bad in ([], {" ": {}}, {"tiny": {"provider": "openai"}},
                        {"tiny": {**asdict(SMALL), "context_window": 0}},
                        {"tiny": {**asdict(SMALL), "api_key": "private-value"}}):
                path.write_text(json.dumps({"models": bad}), encoding="utf-8")
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "models") as error:
                    load_settings_file(path)
                self.assertIn(str(path), str(error.exception))
                self.assertNotIn("private-value", str(error.exception))
        self.assertEqual(parse_models(json.loads(json.dumps({k: asdict(v) for k, v in MODELS.items()}))), MODELS)


class ModelApplicationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "test-only", "AGNES_API_KEY": "test-only"}, clear=True))
        self.create = AsyncMock(return_value=NS(choices=[
            NS(message=NS(content="完成", tool_calls=[]), finish_reason="stop"),
        ]))
        self.factory = Mock(return_value=NS(chat=NS(completions=NS(create=self.create)), close=AsyncMock()))

    async def test_switch_changes_wire_id_and_budget_without_losing_local_name(self):
        store = SessionStore.create(self.root / "old.jsonl", cwd=self.root)
        async with create_session("small", client_factory=self.factory, models=MODELS, initial_store=store) as session:
            self.assertEqual(session.model_spec, SMALL)
            self.assertEqual(session.context_budget.context_window, 4096)
            with self.assertRaises(ContextBudgetExceeded):
                await session.prompt("A" * 24000)
            self.create.assert_not_awaited()
            session.set_model("vision")
            await session.prompt("看图", images=[IMAGE])
            self.assertEqual(self.create.await_args.kwargs["model"], "demo-vision")
            self.assertNotIn("max_tokens", self.create.await_args.kwargs)
            before = store.path.read_bytes()
            for name, reason in [("small", "图片"), ("missing", "未知模型")]:
                with self.assertRaisesRegex(ValueError, reason):
                    session.set_model(name)
                self.assertEqual(session.model_spec, VISION)
                self.assertEqual(session.context_budget.context_window, 8192)
                self.assertEqual(store.path.read_bytes(), before)
            self.assertEqual(store.model_name, "vision")
            self.assertNotIn(b"demo-vision", before)
        self.create.assert_awaited_once()

    async def test_unknown_startup_or_protocol_never_constructs_client(self):
        for name, models, reason in [
            ("missing", MODELS, "未知模型"), ("small", {}, "未知模型"),
            ("other", {"other": ModelSpec("openai", "x", "unknown-api")}, "unknown-api"),
            ("other", {"other": ModelSpec("unknown", "x", "custom")}, "unknown"),
        ]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, reason):
                async with create_agent(name, models=models, client_factory=self.factory):
                    self.fail("不应打开未知模型")
        self.factory.assert_not_called()

    async def test_catalog_rejects_new_image_before_one_shot_client_creation(self):
        with self.assertRaisesRegex(ValueError, "图片"):
            await run_prompt("看图", "small", images=[IMAGE], models=MODELS, client_factory=self.factory)
        self.factory.assert_not_called()

    async def test_explicit_sdk_name_uses_user_catalog_and_rejects_missing_alias(self):
        home = self.root / ".water_agent"
        home.mkdir()
        (home / "settings.json").write_text(json.dumps({
            "model_name": "small", "models": {name: asdict(spec) for name, spec in MODELS.items()},
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "未知模型"):
            async with create_agent("missing", cwd=self.root, client_factory=self.factory):
                self.fail("显式选择的别名仍须在目录中")
        self.factory.assert_not_called()
        async with create_agent("vision", cwd=self.root, client_factory=self.factory, persist=False) as agent:
            self.assertEqual(agent.model_spec, VISION)
            await agent.prompt("看图", stream=False, images=[IMAGE])
        self.assertEqual(self.create.await_args.kwargs["model"], "demo-vision")

    async def test_sdk_resume_checks_history_and_explicit_budget_survives_switch(self):
        path = self.root / "old.jsonl"
        store = SessionStore.create(path, cwd=self.root)
        store.append_model_change("vision")
        store.append_message({"role": "user", "content": [IMAGE]})
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "图片"):
            async with create_agent("small", cwd=self.root, resume=path, models=MODELS, client_factory=self.factory):
                self.fail("旧图片不兼容")
        self.create.assert_not_awaited()
        self.assertEqual(path.read_bytes(), before)
        async with create_agent(cwd=self.root, resume=path, models=MODELS, client_factory=self.factory) as agent:
            self.assertEqual(agent.model_spec, VISION)
            await agent.prompt("继续", stream=False)
        self.assertEqual(self.create.await_args.kwargs["model"], "demo-vision")
        budget = ContextBudget(2048, 256, auto_compact=False)
        async with create_session("small", client_factory=self.factory, models=MODELS, context_budget=budget) as session:
            session.set_model("vision")
            self.assertEqual(session.context_budget, budget)

    async def test_legacy_agnes_and_custom_adapter_keep_distinct_providers(self):
        async with create_agent(agnes=True, client_factory=self.factory, persist=False) as agent:
            self.assertEqual(agent.model_spec.provider, "agnes")
            self.assertEqual(agent.model_spec.api, "openai-completions")
            self.assertIsNone(agent.model_spec.context_window)
        factory = Mock(return_value=AsyncMock())
        models = {"work": ModelSpec("local", "remote-id", "custom")}
        async with create_agent("work", models=models, persist=False, client_factory=self.factory,
                                extensions=[lambda api: api.register_provider("local", factory)]) as agent:
            self.assertEqual(agent.model_spec, models["work"])
        factory.assert_called_once_with("remote-id", [])
        self.factory.assert_called_once()

    async def test_two_aliases_share_an_adapter_but_not_capabilities_or_budget(self):
        restricted = ModelSpec("openai", VISION.model_id, VISION.api, context_window=1024)
        catalog = {"vision": VISION, "limited": restricted}
        budget = ContextBudget(6000, 128, auto_compact=False, keep_recent_tokens=50)
        async with create_session("vision", client_factory=self.factory, models=catalog, context_budget=budget) as session:
            session.set_model("limited")
            self.assertEqual(session.context_budget, ContextBudget(1024, 128, auto_compact=False, keep_recent_tokens=50))
            with self.assertRaisesRegex(ValueError, "图片"):
                await session.prompt("看图", images=[IMAGE])
            self.create.assert_not_awaited()
            session.set_model("vision")
            self.assertEqual(session.context_budget, budget)
            await session.prompt("看图", images=[IMAGE])
        self.factory.assert_called_once()
        self.create.assert_awaited_once()

    async def test_switch_rejects_reserve_exceeding_target_before_recording_change(self):
        store = SessionStore.create(self.root / "budget.jsonl", cwd=self.root)
        async with create_session("vision", client_factory=self.factory, models=MODELS,
                                  context_budget=ContextBudget(8192, 4096), initial_store=store) as session:
            before = store.path.read_bytes()
            with self.assertRaisesRegex(ValueError, "预留"):
                session.set_model("small")
            self.assertEqual(store.path.read_bytes(), before)
            self.assertEqual(session.model_spec, VISION)
            self.assertEqual(session.context_budget.context_window, 8192)

    async def test_cli_settings_alias_and_missing_name(self):
        home = self.root / ".water_agent"
        home.mkdir()
        settings = {"model_name": "small", "models": {name: asdict(spec) for name, spec in MODELS.items()}}
        (home / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        async def invoke(*flags):
            argv = ["--cwd", str(self.root), "--no-tools", "--no-session", *flags, "你好"]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err, patch.object(sys, "stdin", io.StringIO()):
                code = await asyncio.to_thread(main, argv, client_factory=self.factory)
            return code, err.getvalue()

        self.assertEqual(await invoke(), (0, ""))
        self.assertEqual(self.create.await_args.kwargs["model"], "demo-mini")
        code, error = await invoke("--model", "missing")
        self.assertEqual(code, 1)
        self.assertIn("未知模型", error)
        self.factory.assert_called_once()
