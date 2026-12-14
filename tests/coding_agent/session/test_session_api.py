import asyncio
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from water_agent import ModelSpec, create_agent
from water_agent.coding_agent.core.app import create_session
from water_agent.coding_agent.main import main
from water_agent.coding_agent.modes.rpc_mode import run_rpc_mode
from water_agent.coding_agent.session.store import SessionStore


def answer(value="ok"):
    return NS(choices=[NS(message=NS(content=value, tool_calls=[]), finish_reason="stop")],
              usage=NS(prompt_tokens=4, completion_tokens=2, total_tokens=6))


MODELS = {"small": ModelSpec("openai", "s", "openai-completions"),
          "large": ModelSpec("openai", "l", "openai-completions", context_window=16384)}


class SessionApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.root = root / "work"
        self.root.mkdir()
        self.enterContext(patch.object(Path, "home", return_value=root))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "not-for-output"}, clear=True))
        self.request = AsyncMock(return_value=answer())
        self.close = AsyncMock()
        self.factory = Mock(return_value=NS(chat=NS(completions=NS(create=self.request)), close=self.close))
        self.cfg = dict(client_factory=self.factory, models=MODELS, cwd=self.root)

    async def test_empty_incremental_paginated_and_detached_queries(self):
        async with create_agent("small", **self.cfg) as agent:
            self.assertEqual(agent.get_entries(), [])
            self.assertEqual(agent.get_tree(), [])
            self.assertIsNone(agent.get_last_assistant_text())
            self.assertIsNone(agent.session_file)
            await agent.prompt("one", stream=False)
            await agent.prompt("two", stream=False)
            rows = agent.get_entries()
            rows[0]["message"]["content"].clear()
            tree = agent.get_tree()
            tree[0]["children"].clear()
            self.assertTrue(agent.get_entries()[0]["message"]["content"])
            self.assertTrue(agent.get_tree()[0]["children"])
            self.assertEqual(agent.get_entries(since=rows[1]["id"], limit=1), rows[2:3])
            self.assertEqual(agent.get_fork_messages(), [{"entry_id": rows[0]["id"], "text": "one"},
                                                        {"entry_id": rows[2]["id"], "text": "two"}])
            self.assertEqual(agent.get_entries(since=rows[-1]["id"]), [])
            self.assertEqual(agent.get_messages(offset=1, limit=2), agent.messages[1:3])
            self.assertEqual(agent.get_last_assistant_text(), "ok")
            for kwargs in [{"since": "missing"}, {"limit": 0}, {"limit": True}, {"since": []}]:
                with self.assertRaises(ValueError):
                    agent.get_entries(**kwargs)
            with self.assertRaises(ValueError):
                agent.get_messages(offset=-1)

    async def test_queue_and_mutations_during_prompt(self):
        started = asyncio.Event()
        finish = asyncio.Event()
        async def wait(**kwargs):
            started.set()
            await finish.wait()
            return answer()
        self.request.side_effect = wait
        async with create_agent("small", **self.cfg) as agent:
            with self.assertRaises(RuntimeError):
                agent.steer("invalid")
            task = asyncio.create_task(agent.prompt("start", stream=False))
            await asyncio.wait_for(started.wait(), 2)
            agent.steer("steer")
            agent.follow_up("follow")
            self.assertEqual(agent.clear_queue(), {"steering": ["steer"], "followUp": ["follow"]})
            self.assertEqual(agent.clear_queue(), {"steering": [], "followUp": []})
            self.assertEqual([m["name"] for m in agent.get_available_models()], ["small", "large"])
            for operation in (agent.new_session, agent.clone, lambda: agent.set_model("large")):
                with self.assertRaises(RuntimeError):
                    await operation()
            with self.assertRaises(RuntimeError):
                agent.set_session_name("busy")
            finish.set()
            await task
            self.request.assert_awaited_once()
        with self.assertRaises(RuntimeError):
            await agent.new_session()

    async def test_switch_new_fork_clone_and_branch(self):
        async with create_agent("small", **self.cfg) as agent:
            await agent.prompt("first", stream=False)
            await agent.prompt("second", stream=False)
            path = agent.session_file
            ids = [r["id"] for r in agent.get_entries()]
            original = path.read_bytes()
            clone = await agent.clone()
            self.assertEqual(agent.session_file, clone)
            self.assertNotEqual(clone, path)
            self.assertEqual(len(agent.messages), 4)
            await agent.prompt("third", stream=False)
            self.assertEqual(path.read_bytes(), original)
            await agent.switch_session(path)
            self.assertEqual(agent.session_file, path)
            fork = await agent.fork(ids[2])
            self.assertEqual(len(agent.messages), 2)
            self.assertNotEqual(fork, path)
            await agent.switch_session(path)
            self.assertEqual(await agent.branch(ids[1]), ids[1])
            await agent.prompt("alternative", stream=False)
            self.assertEqual(len(agent.get_entries()), 6)
            self.assertEqual(len(agent.messages), 4)
            await agent.set_model("large")
            old_id = agent.get_session_stats()["session_id"]
            await agent.new_session()
            self.assertNotEqual(agent.get_session_stats()["session_id"], old_id)
            self.assertIsNone(agent.session_file)
            self.assertEqual(agent.messages, [])
            self.assertEqual(agent.usage["requests"], 0)
            await agent.set_model("small")
            await agent.switch_session(path)
            self.assertEqual(agent.model_spec, MODELS["large"])
            self.assertEqual(agent.messages[-2]["content"][0]["text"], "alternative")
            self.assertEqual(agent.usage["requests"], 3)
        self.close.assert_awaited_once()

    async def test_switch_failure_preserves_client_model_and_history(self):
        bad = self.root / "bad.jsonl"
        target = SessionStore.create(bad, cwd=self.root)
        target.append_model_change("removed")
        target.append_message({"role": "user", "content": [{"type": "text", "text": "outside"}]})
        other = SessionStore.create(self.root / "outside.jsonl", cwd=self.root.parent)
        other.append_message(target.get_messages()[0])
        async with create_agent("small", **self.cfg) as agent:
            await agent.prompt("original", stream=False)
            before = (agent.session_file, agent.messages, agent.get_session_stats())
            for path in (bad, other.path, self.root / "missing.jsonl"):
                with self.assertRaises(ValueError):
                    await agent.switch_session(path)
                self.assertEqual((agent.session_file, agent.messages, agent.get_session_stats()), before)
            await agent.prompt("again", stream=False)
            self.assertNotIn("outside", str(self.request.await_args.kwargs))

    async def test_session_transition_preserves_previous_resources_if_startup_fails(self):
        log = []
        def register(api):
            def opened(event):
                reason = event["reason"]
                log.append("start " + reason)
                return lambda: log.append("close " + reason)
            def fail(event):
                if event["reason"] == "switch":
                    raise RuntimeError("startup failed")
            api.on("session_start", opened)
            api.on("session_start", fail)
        other = SessionStore.create(self.root / "target.jsonl", cwd=self.root)
        other.append_message({"role":"user", "content":[{"type":"text", "text":"other"}]})
        async with create_agent("small", extensions=[register], **self.cfg) as agent:
            await agent.prompt("original", stream=False)
            old = agent.get_session_stats()
            with self.assertRaises(RuntimeError):
                await agent.switch_session(other.path)
            self.assertEqual(old, agent.get_session_stats())
            self.assertEqual(log, ["start start", "start switch", "close switch"])
            await agent.prompt("again", stream=False)
        self.assertEqual(log[-1], "close start")
        self.close.assert_awaited_once()

    async def test_rpc_queries_and_queue_work_during_prompt_and_block_controls(self):
        started = asyncio.Event()
        async def request(**kwargs):
            started.set()
            await asyncio.Event().wait()
        self.request.side_effect = request
        commands = iter([{"type":"prompt", "message":"hello"}, {"type":"steer", "message":"go"},
                         {"type":"follow_up", "message":"later"}, {"type":"clear_queue"},
                         {"type":"get_messages"}, {"type":"new_session"}, {"type":"set_model", "model":"large"},
                         {"type":"abort"}, {"type":"get_state"}])
        async def read():
            cmd = next(commands, None)
            if not cmd:
                return ""
            if cmd["type"] != "prompt":
                await asyncio.wait_for(started.wait(), 2)
            return json.dumps(cmd)
        rows = []
        async with create_session("small", **self.cfg) as session:
            await run_rpc_mode(session, read_line=read, write=lambda line: rows.append(json.loads(line)))
        results = [r for r in rows if r["type"] == "response"]
        self.assertEqual(results[3]["data"], {"steering": ["go"], "followUp": ["later"]})
        self.assertEqual([r["command"] for r in results if not r["success"]], ["new_session", "set_model"])
        self.assertEqual(results[-1]["data"]["model"], "small")
        self.assertFalse(results[-1]["data"]["isStreaming"])

    async def test_lifecycle_hook_failure_cannot_commit_or_leave_a_copy(self):
        def register(api):
            def fail(event):
                if event["reason"] in ("clone", "fork", "branch", "new"):
                    raise RuntimeError("blocked")
            api.on("session_start", fail)
        async with create_agent("small", extensions=[register], **self.cfg) as agent:
            await agent.prompt("original", stream=False)
            path = agent.session_file
            data = path.read_bytes()
            entries = agent.get_entries()
            previous = agent.get_session_stats()
            for action in (agent.clone, agent.new_session, lambda: agent.fork(entries[1]["id"]),
                           lambda: agent.branch(entries[0]["id"])):
                with self.assertRaisesRegex(RuntimeError, "blocked"):
                    await action()
                self.assertEqual(previous, agent.get_session_stats())
                self.assertEqual(list(path.parent.glob("*.jsonl")), [path])
                self.assertEqual(path.read_bytes(), data)
            await agent.prompt("still active", stream=False)

    async def test_sdk_and_rpc_resume_the_same_named_catalog_entry(self):
        async with create_agent("small", **self.cfg) as agent:
            await agent.set_model("large")
            await agent.prompt("initial", stream=False)
            log = agent.session_file
        settings = self.root.parent / ".water_agent" / "settings.json"
        settings.write_text(json.dumps({"model_name":"small", "models":{
            name: {"provider":spec.provider, "model_id":spec.model_id, "api":spec.api}
            for name,spec in MODELS.items()}}), encoding="utf-8")
        async with create_agent(cwd=self.root, client_factory=self.factory, continue_recent=True) as agent:
            self.assertEqual(agent.session_file, log)
            self.assertEqual(agent.model_spec.model_id, "l")
            session_id = agent.get_session_stats()["session_id"]
        with patch.object(sys, "stdin", io.StringIO('{"type":"get_state"}\n')), redirect_stdout(io.StringIO()) as out:
            code = await asyncio.to_thread(main, ["--mode","rpc","--continue","--no-tools","--cwd",str(self.root),"-nc"],
                                           client_factory=self.factory)
        self.assertEqual(code, 0)
        state = json.loads(out.getvalue())["data"]
        self.assertEqual((state["model"], state["sessionId"]), ("large", session_id))

    async def test_export_rejects_outside_symlink_and_invalid_destination(self):
        alias = self.root / "linked"
        outside = self.root.parent / "other"
        outside.mkdir()
        try:
            alias.symlink_to(outside, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
            # 无管理员权限的 Windows 用真实目录联接验证相同的路径边界。
            import _winapi
            _winapi.CreateJunction(str(outside), str(alias))
            self.addCleanup(alias.rmdir)
        async with create_agent("small", **self.cfg) as agent:
            await agent.prompt("sample", stream=False)
            with self.assertWarns(UserWarning), self.assertRaises(ValueError):
                await agent.export_jsonl("linked/outside.jsonl")
            self.assertFalse((outside / "outside.jsonl").exists())

    async def test_switch_model_failure_with_image_keeps_original_session(self):
        target = SessionStore.create(self.root / "image.jsonl", cwd=self.root)
        target.append_model_change("large")
        target.append_message({"role":"user", "content":[{"type":"image","mime_type":"image/png","data":"YWJj"}]})
        async with create_agent("small", **self.cfg) as agent:
            await agent.prompt("original", stream=False)
            original = agent.get_session_stats()
            with self.assertRaisesRegex(ValueError, "图片"):
                await agent.switch_session(target.path)
            self.assertEqual(original, agent.get_session_stats())

    async def test_jsonl_includes_all_branches_and_html_shows_only_active_one(self):
        async with create_agent("small", **self.cfg) as agent:
            await agent.prompt("root", stream=False)
            root = agent.get_entries()[-1]["id"]
            await agent.prompt("inactive-marker", stream=False)
            await agent.branch(root)
            await agent.prompt("active-marker", stream=False)
            with self.assertWarns(UserWarning):
                backup = await agent.export_jsonl("all.jsonl")
                page = await agent.export_html("active.html")
            self.assertNotIn("inactive-marker", page.read_text(encoding="utf-8"))
            self.assertIn("active-marker", page.read_text(encoding="utf-8"))
            self.assertEqual(SessionStore.open(backup).get_entries(), agent.get_entries())
            self.assertEqual(len(SessionStore.open(backup).get_tree()[0]["children"][0]["children"]), 2)

    async def test_name_stats_export_and_reopen(self):
        self.request.return_value = answer("<script>alert(1)</script>")
        async with create_agent("small", system_prompt="hidden-system", **self.cfg) as agent:
            agent.set_session_name("A & B")
            with self.assertRaises(ValueError):
                agent.set_session_name("   ")
            await agent.prompt("<img src=x onerror=run()>", stream=False)
            stats = agent.get_session_stats()
            self.assertEqual(stats["name"], "A & B")
            self.assertEqual(stats["user_messages"], 1)
            self.assertEqual(stats["assistant_messages"], 1)
            self.assertEqual(stats["usage"]["total_tokens"], 6)
            with self.assertWarns(UserWarning):
                page = await agent.export_html("report.html")
            raw = page.read_text(encoding="utf-8")
            self.assertIn("A &amp; B", raw)
            self.assertIn("&lt;script&gt;", raw)
            for unsafe in ("<script>", "<img src=x", "not-for-output", "hidden-system"):
                self.assertNotIn(unsafe, raw)
            with self.assertWarns(UserWarning):
                backup = await agent.export_jsonl("backup.jsonl")
            self.assertNotIn(b"not-for-output", backup.read_bytes())
            for item in ["../escape.html", "x.jsonl", "x.html:other.html", "report.html"]:
                with self.assertWarns(UserWarning), self.assertRaises((ValueError, OSError)):
                    await agent.export_html(item)
            self.assertEqual(page.read_text(encoding="utf-8"), raw)
        async with create_agent(resume=backup, **self.cfg) as agent:
            self.assertEqual(agent.get_session_stats()["name"], "A & B")
            self.assertEqual(agent.usage["requests"], 1)
            await agent.prompt("continue", stream=False)
            self.assertEqual(len(agent.messages), 4)

    async def test_memory_only_explicit_export_does_not_enable_autosave(self):
        async with create_agent("small", persist=False, **self.cfg) as agent:
            await agent.prompt("demo", stream=False)
            with self.assertWarns(UserWarning):
                path = await agent.export_jsonl("memory.jsonl")
            self.assertEqual(SessionStore.open(path).get_messages(), agent.messages)
            self.assertIsNone(agent.session_file)
            with self.assertRaises(RuntimeError):
                await agent.switch_session(path)

    async def test_sdk_does_not_opt_into_project_resources_or_workspace_tools(self):
        directory = self.root / ".water_agent"
        directory.mkdir()
        (directory / "settings.json").write_text('{"model_name":"untrusted","enabled_tools":["write"]}')
        extension = directory / "extensions"
        extension.mkdir()
        (extension / "bad.py").write_text("raise AssertionError('must not run')")
        async with create_agent("small", **self.cfg) as agent:
            await agent.prompt("test", stream=False)
        self.assertNotIn("tools", self.request.await_args.kwargs)
        self.assertEqual(self.request.await_args.kwargs["model"], "s")

    async def test_rpc_contract_and_invalid_parameters(self):
        path = self.root / "current.jsonl"
        store = SessionStore.create(path, cwd=self.root)
        async with create_session("small", initial_store=store,
                                  store_factory=lambda: SessionStore.create(self.root / "new.jsonl", cwd=self.root),
                                  **self.cfg) as session:
            await session.prompt("first")
            first = store.get_branch()[0]["id"]
            lines = iter([
                {"type": "get_entries", "since": first}, {"type": "get_entries", "since": "bad"},
                {"type": "get_tree"}, {"type": "get_messages", "limit": 1}, {"type": "get_last_assistant_text"},
                {"type": "get_available_models"}, {"type": "set_model", "provider": "openai", "modelId": "l"},
                {"type": "set_session_name", "name": "Demo"}, {"type": "get_session_stats"},
                {"type": "export_html", "outputPath": "rpc.html"}, {"type": "export_jsonl", "outputPath": "rpc.jsonl"},
                {"type": "clone"}, {"type": "get_state"}, {"type": "switch_session", "sessionPath": str(path)},
                {"type": "branch", "entryId": "unknown"}, {"type": "fork", "entryId": first},
                {"type": "new_session"}, {"type": "get_state"}, {"type": "clear_queue"},
                {"type": "get_messages", "offset": True}, {"type": "set_model", "model": "missing"},
                {"type": "get_entries", "limit": []}, {"type": "get_state"},
            ])
            output = []
            async def read():
                data = next(lines, None)
                return json.dumps(data) if data else ""
            await run_rpc_mode(session, read_line=read, write=output.append)
        records = [json.loads(line) for line in output]
        self.assertEqual([i for i,r in enumerate(records) if not r["success"]], [1,14,19,20,21])
        data = [r.get("data") for r in records]
        self.assertEqual(len(data[0]["entries"]), 1)
        self.assertEqual(data[2]["leafId"], store.leaf_id)
        self.assertEqual(len(data[3]["messages"]), 1)
        self.assertEqual(data[4]["text"], "ok")
        self.assertEqual(data[8]["name"], "Demo")
        self.assertIn("敏感", data[9]["warning"])
        self.assertEqual(data[10]["path"], str(self.root / "rpc.jsonl"))
        self.assertNotEqual(data[12]["sessionId"], store.header["id"])
        self.assertEqual(data[15]["text"], "first")
        self.assertNotEqual(data[12]["sessionId"], data[17]["sessionId"])
        self.assertEqual(data[22]["messageCount"], 0)
        self.assertNotIn("not-for-output", str(records))

    async def test_cli_rpc_new_session_has_a_distinct_persisted_id(self):
        directory = self.root / "sessions"
        commands = ["get_state", "new_session", "get_state", "prompt"]
        stdin = io.StringIO("".join(json.dumps({"id":str(i), "type":kind, "message":"hello"}) + "\n"
                                    for i,kind in enumerate(commands)))
        with patch.object(sys, "stdin", stdin), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            status = await asyncio.to_thread(main, ["--mode","rpc","--no-stream","--no-tools","--model","demo",
                "--session-dir", str(directory),"--cwd", str(self.root),"-nc"], client_factory=self.factory)
        rows = [json.loads(line) for line in out.getvalue().splitlines() if json.loads(line)["type"] == "response"]
        self.assertEqual(status, 0)
        self.assertTrue(rows[1]["success"])
        self.assertNotEqual(rows[0]["data"]["sessionId"], rows[2]["data"]["sessionId"])
        path, = directory.glob("*.jsonl")
        self.assertEqual(SessionStore.open(path).header["id"], rows[2]["data"]["sessionId"])
