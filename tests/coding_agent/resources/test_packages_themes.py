import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.main import main
from water_agent.coding_agent.modes.interactive import run_interactive
from water_agent.coding_agent.resources.packages import discover_packages, package_specs
from water_agent.coding_agent.resources.themes import Theme, discover_themes, terminal_colors_enabled
from water_agent.coding_agent.session.session import AgentSession


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")


OCEAN = {"name": "ocean", "colors": {"assistant": "#38BDF8", "user": "#AABBCC", "error": "#FF7070"}}


class PackagesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.home = self.root / "home"
        self.user = self.home / ".water_agent"
        self.cwd = self.root / "workspace"
        self.project = self.cwd / ".water_agent"
        self.pack = self.project / "packs" / "study"
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "fake"}))
        put(self.pack / "skills" / "study" / "SKILL.md", "---\nname: study\ndescription: 学习指南\n---\n练习正文")
        put(self.pack / "prompts" / "explain.md", "解释 $1")
        put(self.pack / "extensions" / "hello.py",
            'def register(api):\n    api.register_command("hello", lambda args: "你好 " + args)\n')
        put(self.pack / "themes" / "ocean.json", OCEAN)
        put(self.project / "settings.json", {"packages": ["./packs/study"], "theme": "ocean"})
        answer = SimpleNamespace(message=SimpleNamespace(content="完成", tool_calls=[]), finish_reason="stop")
        self.create = AsyncMock(return_value=SimpleNamespace(choices=[answer]))
        self.factory = Mock(return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)), close=AsyncMock()))

    def cli(self, *args, stdin="", code=0):
        self.create.reset_mock()
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err, \
                patch("sys.stdin", io.StringIO(stdin)):
            actual = main(["--model", "demo", "--cwd", str(self.cwd), "--no-stream", "--no-session",
                           "-nc", *args], client_factory=self.factory)
        self.assertEqual(actual, code, err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_package_loads_all_four_resource_types_only_after_trust(self):
        out, _ = self.cli("--no-approve", "/hello 小明")
        self.assertEqual(out, "完成\n")
        self.assertEqual(self.create.await_args.kwargs["messages"], [{"role":"user","content":"/hello 小明"}])
        out, _ = self.cli("--approve", "/hello 小明")
        self.assertEqual(out, "你好 小明\n")
        self.create.assert_not_awaited()
        self.cli("--approve", "/explain Python")
        messages = self.create.await_args.kwargs["messages"]
        self.assertIn("学习指南", messages[0]["content"])
        self.assertNotIn("练习正文", messages[0]["content"])
        self.assertEqual(messages[-1]["content"], "解释 Python")
        out, _ = self.cli("--interactive", "--approve", stdin="/packages\n/theme\n/exit\n")
        self.assertIn("study", out)
        self.assertIn("当前主题：ocean", out)
        self.assertNotIn("\x1b", out)

    def test_distinct_packages_merge_and_project_can_disable_one_user_package(self):
        put(self.user / "packs" / "common" / "prompts" / "brief.md", "用户模板")
        put(self.user / "settings.json", {"packages": ["packs/common", str(self.pack)]})
        put(self.project / "settings.json", {"packages": [{"source":"packs/study", "enabled":False}]})
        self.cli("--approve", "/brief")
        self.assertEqual(self.create.await_args.kwargs["messages"][-1]["content"], "用户模板")
        self.cli("--approve", "/explain Python")
        self.assertEqual(self.create.await_args.kwargs["messages"][-1]["content"], "/explain Python")
        out, _ = self.cli("--no-approve", "/hello test")
        self.assertIn("你好 test", out)

    def test_cli_explicit_package_and_disable_flags(self):
        args = ["--no-approve", "--package", ".water_agent/packs/study"]
        out, _ = self.cli(*args, "/hello Ada")
        self.assertEqual(out, "你好 Ada\n")
        for flags in (["--approve", "--no-packages"], [*args, "--no-skills", "--no-prompt-templates"]):
            self.cli(*flags, "/explain Python")
            self.assertEqual(self.create.await_args.kwargs["messages"], [{"role":"user","content":"/explain Python"}])

    def test_deduplication_and_skipping_disabled_or_missing_packages(self):
        warnings = []
        specs = package_specs(["packs/study", str(self.pack), "missing", {"source":"off","enabled":False}], self.project)
        packages = discover_packages(specs, warnings.append)
        self.assertEqual(packages.extensions, [self.pack / "extensions" / "hello.py"])
        self.assertEqual(len(warnings), 1)
        self.assertIn("missing", warnings[0])
        for invalid in ("abc", [""], [{"source":"a","enabled":"false"}], [{"source":"a","extensions":[]}] ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                package_specs(invalid, self.project)

    def test_untrusted_and_disabled_packages_do_not_execute_python(self):
        put(self.pack / "extensions" / "crash.py", 'raise AssertionError("不能执行")')
        for options in (["--no-approve"], ["--approve","--no-packages"]):
            self.cli(*options, "你好")
        put(self.project / "settings.json", {"packages": [{"source":"packs/study","enabled":False}]})
        self.cli("--approve", "你好")

    def test_theme_precedence_and_temporary_switch(self):
        put(self.user / "settings.json", {"theme":"dark"})
        for flags, expected in ((["--no-approve"],"dark"), (["--approve"],"ocean"),
                                (["--approve","--use-theme","light"],"light")):
            out, _ = self.cli("--interactive", *flags, stdin="/theme\n/theme system\n/theme unknown\n/theme\n/exit\n")
            self.assertIn(f"当前主题：{expected}", out)
            self.assertIn("未知主题", out)
            self.assertIn("当前主题：system", out)
            self.create.assert_not_awaited()
        self.assertEqual(json.loads((self.project / "settings.json").read_text())["theme"], "ocean")

    def test_invalid_theme_is_skipped_and_invalid_settings_fail_clearly(self):
        put(self.pack / "themes" / "ocean.json", {"name":"ocean","colors":{"assistant":"\x1b[31m"}})
        out, err = self.cli("--interactive", "--approve", stdin="/theme\n/exit\n")
        self.assertIn("ocean", err)
        self.assertIn("当前主题：system", out)
        put(self.project / "settings.json", {"theme":42})
        _, err = self.cli("--approve", "test", code=1)
        self.assertIn("theme", err)
        self.create.assert_not_awaited()

    def test_output_protocols_remain_plain_text(self):
        for mode in ("json","rpc"):
            args = ["/explain Python"] if mode == "json" else []
            out, _ = self.cli("--approve","--theme","ocean","--mode", mode, *args, stdin='{"type":"get_state"}\n')
            records = [json.loads(line) for line in out.splitlines()]
            self.assertTrue(records)
            self.assertNotIn("\\u001b", out)
            self.assertNotIn("\x1b", str(records))

    def test_theme_lookup_validates_colors_and_preserves_first_definition(self):
        put(self.user / "themes" / "ocean.json", {"name":"ocean","colors":{"assistant":"#112233"}})
        put(self.user / "themes" / "bad.json", "not-json")
        warnings = []
        themes = discover_themes([self.user / "themes", self.pack / "themes"], warnings.append)
        self.assertEqual(themes["ocean"].paint("assistant", "Agent："), "\x1b[38;2;17;34;51mAgent：\x1b[0m")
        self.assertEqual(themes["ocean"].paint("tool", "read"), "read")
        self.assertEqual(len(warnings), 2)

    def test_no_color_and_redirection(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(terminal_colors_enabled(False))
            self.assertTrue(terminal_colors_enabled(True))
            os.environ["NO_COLOR"] = "1"
            self.assertFalse(terminal_colors_enabled(True))


class ThemeOutputTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_and_non_stream_color_labels_only(self):
        async def model(messages, on_text_delta=None):
            if on_text_delta:
                on_text_delta("正文")
            return {"role":"assistant", "stop_reason":"stop", "content":[{"type":"text","text":"正文"}]}

        for stream in (True, False):
            session = AgentSession(model, {})
            prompts, lines = [], []
            inputs = iter(["/theme ocean", "用户问题", "/exit"])

            async def read(prompt):
                prompts.append(prompt)
                return next(inputs)

            await run_interactive(session, read_line=read, write_line=lines.append,
                                  write_chunk=lines.append if stream else None,
                                  themes={"ocean": Theme(**OCEAN)}, color=True)
            self.assertIn("\x1b[38;2;170;187;204m你：\x1b[0m", prompts)
            self.assertIn("\x1b[38;2;56;189;248mAgent：\x1b[0m正文", "".join(lines))
            self.assertEqual(session.messages[-1]["content"][0]["text"], "正文")
