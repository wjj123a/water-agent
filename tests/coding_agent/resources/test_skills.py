import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent import create_agent, discover_skills
from water_agent.coding_agent.main import main
from water_agent.coding_agent.resources.skills import (
    Skill,
    expand_skill_command,
    format_skills_for_prompt,
    load_skill_body,
)
from water_agent.coding_agent.session.session import AgentSession


def make_skill(root, name, *, description="检查代码", body="先运行测试。", extra=""):
    path = root / name / "SKILL.md"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n{extra}---\n{body}\n", encoding="utf-8")
    return path


def reply(text, calls=None):
    message = SimpleNamespace(content=text, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")])


class SkillTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.home = root / "home"
        self.cwd = root / "work"
        self.cwd.mkdir()
        self.user = self.home / ".water_agent"
        self.project = self.cwd / ".water_agent" / "skills"
        self.warnings = []
        self.enterContext(patch.object(Path, "home", return_value=self.home))

    def discover(self, *, trusted=True):
        return discover_skills(self.cwd, user_dir=self.user, project_trusted=trusted, warn=self.warnings.append)

    def test_discovery_order_trust_and_skill_roots(self):
        user = make_skill(self.user / "skills" / "category", "review")
        make_skill(user.parent / "references", "nested")
        make_skill(self.project, "review", body="不应覆盖用户技能")
        make_skill(self.project, "project-only")
        make_skill(self.home / ".agents" / "skills", "shared")
        make_skill(self.cwd / ".agents" / "skills", "workspace")
        make_skill(self.project / ".hidden", "hidden")
        self.assertEqual(list(self.discover(trusted=False)), ["review", "shared"])
        found = self.discover()
        self.assertEqual(set(found), {"review", "shared", "project-only", "workspace"})
        self.assertEqual(found["review"], Skill("review", "检查代码", user))
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("review", self.warnings[0])

    def test_yaml_bom_multiline_fallback_name_and_xml_escape(self):
        path = make_skill(self.project, "check")
        path.write_text('---\ndescription: >-\n  a < b & c\n  第二行\n---\nBODY', encoding="utf-8-sig")
        found = self.discover()
        self.assertEqual(found["check"].description, "a < b & c 第二行")
        prompt = format_skills_for_prompt(found)
        self.assertIn("a &lt; b &amp; c 第二行", prompt)
        self.assertIn(str(path), prompt)
        self.assertNotIn("BODY", prompt)

    def test_invalid_metadata_is_reported_without_losing_valid_skills(self):
        make_skill(self.project, "valid")
        for name, header in [("empty", "description: ''"), ("malformed", "description: ["),
                             ("missing", "name: missing"), ("wrong", "description: 123"),
                             ("bad", "description: ok\ndisable-model-invocation: invalid")]:
            make_skill(self.project, name).write_text(f"---\n{header}\n---\nSECRET", encoding="utf-8")
        self.assertEqual(list(self.discover()), ["valid"])
        self.assertEqual(len(self.warnings), 5)
        self.assertNotIn("SECRET", str(self.warnings))

    def test_discovery_does_not_decode_body_and_manual_load_uses_current_file(self):
        path = make_skill(self.project, "review")
        path.write_bytes(b"---\ndescription: Demo\n---\n\xff")
        skill = self.discover()["review"]
        with self.assertRaises(ValueError):
            load_skill_body(skill)
        make_skill(self.project, "review", body="updated")
        self.assertEqual(load_skill_body(skill), "updated")
        path.unlink()
        with self.assertRaises(OSError):
            load_skill_body(skill)

    def test_manual_only_and_unknown_skills(self):
        path = make_skill(self.project, "private", extra="disable-model-invocation: true\n", body="内部流程")
        found = self.discover()
        self.assertEqual(format_skills_for_prompt(found), "")
        expanded = expand_skill_command("/skill:private 检查 app.py", found)
        self.assertIn("内部流程", expanded)
        self.assertIn(str(path.parent), expanded)
        self.assertNotIn("disable-model-invocation", expanded)
        self.assertTrue(expanded.endswith("检查 app.py"))
        self.assertEqual(expand_skill_command("普通输入", found), "普通输入")
        with self.assertRaises(ValueError):
            expand_skill_command("/skill:../private", found)

    def test_queued_commands_expand_before_they_enter_the_queue(self):
        make_skill(self.project, "review", body="先核对改动")
        session = AgentSession(AsyncMock(), {}, skills=self.discover())
        session.steer("/skill:review 检查 a")
        session.follow_up("/skill:review 检查 b")
        pending = session.clear_queue()
        for content, request in ((pending["steering"][0], "检查 a"), (pending["followUp"][0], "检查 b")):
            self.assertIn("先核对改动", content)
            self.assertTrue(content.endswith(request))

    def test_diagnostics_do_not_break_json_mode(self):
        make_skill(self.project, "broken", description="[]")
        code, out, err, _ = self.invoke(
            ["--approve", "--mode", "json", "--no-stream", "你好"], reply("好"))
        self.assertEqual(code, 0)
        self.assertIn("broken", err)
        self.assertNotIn("broken", out)
        self.assertEqual([json.loads(line)["type"] for line in out.splitlines()], [
            "session", "agent_start", "turn_start", "message_start", "message_update",
            "message_end", "turn_end", "agent_end",
        ])

    def invoke(self, args, *responses, stdin=""):
        create = AsyncMock(side_effect=responses)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        argv = ["--model", "demo", "--cwd", str(self.cwd), "--no-session", "-nc", *args]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake"}), patch.object(sys, "stdin", io.StringIO(stdin)), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            code = main(argv, client_factory=Mock(return_value=client))
        return code, out.getvalue(), err.getvalue(), [c.kwargs for c in create.await_args_list]

    def test_model_can_read_body_only_after_seeing_catalog(self):
        path = make_skill(self.project, "review", body="BODY-123")
        call = SimpleNamespace(id="skill", function=SimpleNamespace(name="read", arguments=json.dumps({"path": str(path)})))
        code, out, err, requests = self.invoke(
            ["--approve", "--tools", "read", "--system-prompt", "基础规则", "检查代码"],
            reply(None, [call]), reply("完成"))
        self.assertEqual((code, out, err), (0, "完成\n", ""))
        first = requests[0]["messages"]
        self.assertEqual([m["role"] for m in first], ["system", "user"])
        self.assertIn("基础规则", first[0]["content"])
        self.assertIn("<name>review</name>", first[0]["content"])
        self.assertNotIn("BODY-123", str(first))
        self.assertEqual(requests[1]["messages"][-1]["role"], "tool")
        self.assertIn("BODY-123", requests[1]["messages"][-1]["content"])
        self.assertEqual([t["function"]["name"] for t in requests[0]["tools"]], ["read"])

    def test_untrusted_disabled_and_no_read_do_not_advertise(self):
        make_skill(self.project, "review")
        for flags in (["--no-approve"], ["--approve", "--no-skills"], ["--approve", "--no-tools"],
                      ["--approve", "--tools", "ls"]):
            with self.subTest(flags=flags):
                _, _, _, requests = self.invoke([*flags, "你好"], reply("你好"))
                self.assertEqual(requests[0]["messages"], [{"role": "user", "content": "你好"}])

    def test_explicit_command_and_attachment_without_read_tool(self):
        make_skill(self.project, "review", body="BODY-ONLY", extra="disable-model-invocation: true\n")
        (self.cwd / "a.txt").write_text("附件", encoding="utf-8")
        code, _, _, requests = self.invoke(
            ["--approve", "--no-tools", "/skill:review 检查文件", "@a.txt"], reply("完成"))
        self.assertEqual(code, 0)
        self.assertNotIn("tools", requests[0])
        content = requests[0]["messages"][-1]["content"]
        self.assertIn("附件", content)
        self.assertIn("BODY-ONLY", content)
        self.assertTrue(content.endswith("检查文件"))

    def test_interactive_catalog_and_disabled_skill(self):
        make_skill(self.project, "review")
        code, out, _, requests = self.invoke(["--interactive", "--approve"], stdin="/skills\n/exit\n")
        self.assertEqual((code, requests), (0, []))
        self.assertIn("/skill:review", out)
        code, _, err, requests = self.invoke(["--approve", "--no-skills", "/skill:review"])
        self.assertEqual((code, requests), (1, []))
        self.assertIn("review", err)


class SdkSkillTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_sdk_catalog(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"OPENAI_API_KEY": "fake"}):
            root = Path(folder)
            make_skill(root / ".water_agent" / "skills", "review", body="SDK-BODY")
            skills = discover_skills(root, user_dir=root / "home" / ".water_agent", project_trusted=True)
            create = AsyncMock(return_value=reply("完成"))
            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
            async with create_agent("demo", cwd=root, client_factory=Mock(return_value=client),
                                    skills=skills, persist=False, enabled_tools=["read"]) as agent:
                await agent.prompt("/skill:review 复核")
                self.assertIn("SDK-BODY", agent.messages[-2]["content"][0]["text"])
            self.assertNotIn("SDK-BODY", create.await_args.kwargs["messages"][0]["content"])
            client.close.assert_awaited_once()
