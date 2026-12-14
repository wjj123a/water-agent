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

from water_agent import PromptTemplate, create_agent, discover_prompt_templates
from water_agent.coding_agent.main import main
from water_agent.coding_agent.resources.prompt_templates import (
    expand_prompt_template,
    parse_command_args,
    substitute_args,
)
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore


def template(folder, name, content):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.md"
    path.write_text(content, encoding="utf-8")
    return path


def response():
    message = SimpleNamespace(content="完成", tool_calls=[])
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


class TemplateSyntaxTests(unittest.TestCase):
    def test_quoted_empty_apostrophes_and_paths(self):
        self.assertEqual(parse_command_args(r'''"src/main app.py" '' "a \"quote\"" doesn't C:\new\file'''),
                         ["src/main app.py", "", 'a "quote"', "doesn't", r"C:\new\file"])
        self.assertEqual(parse_command_args("  'a b'\tc\n\"未闭合 文本"), ["a b", "c", '"未闭合', "文本"])
        self.assertEqual(parse_command_args(r"""'a \'b\'' "C:\my docs\file.txt" "" """),
                         ["a 'b'", r"C:\my docs\file.txt", ""])
        self.assertEqual(parse_command_args(""), [])

    def test_positional_all_defaults_and_slices(self):
        args = ["a", "b c", "d"]
        self.assertEqual(substitute_args("$1|$2|$9|$0|$@|$ARGUMENTS", args), "a|b c|||a b c d|a b c d")
        self.assertEqual(substitute_args("${@:2}|${@:2:1}|${@:0:1}|${@:2:0}|${@:8}", args), "b c d|b c|a||")
        self.assertEqual(substitute_args("${1:-默认}|${2:-备用}|${3:-空}", ["", "b"]), "默认|b|空")
        self.assertEqual(substitute_args("${@:-无}|${ARGUMENTS:-无}", []), "无|无")
        self.assertEqual(substitute_args("$10/$11", [str(i) for i in range(1, 11)]), "10/")

    def test_values_and_commands_never_expand_twice(self):
        self.assertEqual(substitute_args("$1 ${2:-$1} $@", ["$ARGUMENTS"]), "$ARGUMENTS $1 $ARGUMENTS")
        table = {name: PromptTemplate(name, "desc", body, Path(name + ".md"))
                 for name, body in [("a", "/b $1"), ("b", "不应展开"), ("exit", "冲突")]}
        self.assertEqual(expand_prompt_template("/a x", table), "/b x")
        for text in ("普通 /a x", "/unknown x", "/exit", "/skill:review", "/"):
            self.assertEqual(expand_prompt_template(text, table), text)


class TemplateTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.home = root / "home"
        self.cwd = root / "work"
        self.cwd.mkdir()
        self.user = self.home / ".water_agent" / "prompts"
        self.project = self.cwd / ".water_agent" / "prompts"
        self.enterContext(patch.object(Path, "home", return_value=self.home))

    def test_trust_order_and_shallow_discovery(self):
        original = template(self.user, "review", "用户版 $1")
        template(self.project, "review", "项目版")
        template(self.project, "local", "本地")
        template(self.project / "nested", "hidden", "不可见")
        template(self.cwd / "extra", "explicit", "额外")
        self.assertEqual(list(discover_prompt_templates(self.cwd)), ["review"])
        warnings = []
        found = discover_prompt_templates(self.cwd, project_trusted=True, paths=["extra"], warn=warnings.append)
        self.assertEqual(set(found), {"review", "local", "explicit"})
        self.assertEqual(found["review"].path, original)
        self.assertEqual(len(warnings), 1)
        self.assertIn("review", warnings[0])

    def test_optional_yaml_bom_and_bad_files(self):
        template(self.user, "review", '\ufeff---\ndescription: 检查文件\nargument-hint: "<文件> [重点]"\n---\n检查 $1\n')
        template(self.user, "plain", "\n第一行\n第二行\n")
        template(self.user, "broken", "---\ndescription: [\n---\n问题")
        template(self.user, "compact", "不能覆盖系统命令")
        template(self.user, "empty", " \n")
        template(self.user, "bad", "原文").write_bytes(b"\xff")
        warnings = []
        found = discover_prompt_templates(self.cwd, warn=warnings.append)
        self.assertEqual(set(found), {"review", "plain"})
        self.assertEqual(len(warnings), 4)
        self.assertEqual(found["review"].argument_hint, "<文件> [重点]")
        self.assertEqual(found["review"].description, "检查文件")
        self.assertEqual(found["plain"].description, "第一行")
        self.assertEqual(expand_prompt_template("/review app.py", found), "检查 app.py")

    def invoke(self, *args, stdin=""):
        create = AsyncMock(return_value=response())
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        argv = ["--model", "demo", "--cwd", str(self.cwd), "--no-tools", "--no-stream", "-nc", *args]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake"}), patch.object(sys, "stdin", io.StringIO(stdin)), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            code = main(argv, client_factory=Mock(return_value=client))
        self.assertEqual(code, 0, err.getvalue())
        return out.getvalue(), err.getvalue(), [c.kwargs["messages"] for c in create.await_args_list]

    def test_cli_expands_and_persists_text_without_injecting_templates_into_system(self):
        path = template(self.project, "review", "检查 $1，重点关注 ${2:-正确性}。")
        template(self.project, "other", "OTHER-TEMPLATE")
        _, _, requests = self.invoke("--approve", "--session-dir", "logs", '/review "src/main app.py" 并发')
        self.assertEqual(requests[0], [{"role": "user", "content": "检查 src/main app.py，重点关注 并发。"}])
        path.write_text("新版本 $1", encoding="utf-8")
        _, _, requests = self.invoke("--approve", "--session-dir", "logs", "--continue", "/review b")
        self.assertEqual(requests[0][0]["content"], "检查 src/main app.py，重点关注 并发。")
        self.assertEqual(requests[0][-1]["content"], "新版本 b")
        saved = SessionStore.open_recent(self.cwd / "logs", cwd=self.cwd)
        self.assertEqual(saved.get_messages()[0]["content"][0]["text"], requests[0][0]["content"])

    def test_explicit_template_attachment_and_disabled_discovery(self):
        template(self.cwd, "brief", "总结 ${1:-附件}")
        (self.cwd / "a.txt").write_text("正文", encoding="utf-8")
        _, _, requests = self.invoke("--no-approve", "--prompt-template", "brief.md", "/brief", "@a.txt")
        self.assertIn("正文", requests[0][0]["content"])
        self.assertTrue(requests[0][0]["content"].endswith("总结 附件"))
        template(self.project, "brief", "不应出现")
        for flags in (["--no-approve"], ["--approve", "--no-prompt-templates"]):
            _, _, requests = self.invoke(*flags, "/brief")
            self.assertEqual(requests[0][0]["content"], "/brief")

    def test_interactive_list_and_rpc_expansion(self):
        template(self.user, "review", '---\ndescription: 检查文件\nargument-hint: "<文件>"\n---\n检查 $1')
        out, _, requests = self.invoke("--interactive", stdin="/prompts\n/review a.py\n/exit\n")
        self.assertIn("/review <文件>", out)
        self.assertIn("检查文件", out)
        self.assertEqual(requests, [[{"role": "user", "content": "检查 a.py"}]])
        out, _, requests = self.invoke("--mode", "rpc", stdin='{"id":"1","type":"prompt","message":"/review b.py"}\n')
        self.assertEqual(requests[0][0]["content"], "检查 b.py")
        self.assertEqual(json.loads(out.splitlines()[-1])["type"], "agent_settled")


class AsyncTemplateTests(unittest.IsolatedAsyncioTestCase):
    async def test_queue_and_non_recursive_skill_command(self):
        template1 = PromptTemplate("demo", "", "任务 $1", Path("demo.md"))
        template2 = PromptTemplate("literal", "", "/skill:missing $1", Path("literal.md"))
        model = AsyncMock(return_value={"role": "assistant", "content": [{"type": "text", "text": "OK"}]})
        session = AgentSession(model, {}, prompt_templates={"demo": template1, "literal": template2})
        session.steer("/demo 引导")
        session.follow_up("/demo 后续")
        history = await session.prompt("/literal 测试")
        self.assertEqual([m["content"][0]["text"] for m in history if m["role"] == "user"],
                         ["/skill:missing 测试", "任务 引导", "任务 后续"])

    async def test_sdk_only_uses_supplied_templates(self):
        with TemporaryDirectory() as root, patch.dict(os.environ, {"OPENAI_API_KEY": "fake"}):
            template(Path(root) / ".water_agent" / "prompts", "explain", "解释 $@")
            found = discover_prompt_templates(root, user_dir=Path(root) / "home", project_trusted=True)
            for table, expected in ((None, "/explain async def"), (found, "解释 async def")):
                create = AsyncMock(return_value=response())
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
                async with create_agent("demo", cwd=root, prompt_templates=table,
                                        persist=False, client_factory=Mock(return_value=client)) as agent:
                    await agent.prompt("/explain async def")
                self.assertEqual(create.await_args.kwargs["messages"][0]["content"], expected)
