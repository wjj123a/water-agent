import base64
import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from water_agent.coding_agent.context.attachments import build_initial_prompt, process_file_arguments
from water_agent.coding_agent.context.context_files import (
    load_context_file,
    load_project_context_files,
    render_project_context,
)
from water_agent.coding_agent.context.system_prompt import build_system_prompt, load_system_prompt_files


class ContextFileTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.directory = root / "项目"
        self.directory.mkdir()

    def test_override_wins_and_preserves_utf8_text_without_bom(self):
        (self.directory / "AGENTS.md").write_text("普通说明", encoding="utf-8")
        override = self.directory / "AGENTS.override.md"
        override.write_bytes("\ufeff  运行测试\n".encode("utf-8"))
        self.assertEqual(
            load_context_file(str(self.directory)),
            {"path": str(override), "content": "  运行测试\n"},
        )

    def test_empty_agents_file_still_precedes_claude(self):
        agents = self.directory / "AGENTS.md"
        agents.touch()
        (self.directory / "CLAUDE.md").write_text("备用", encoding="utf-8")
        self.assertEqual(load_context_file(self.directory), {"path": str(agents), "content": ""})

    def test_directories_are_skipped_silently(self):
        (self.directory / "AGENTS.override.md").mkdir()
        (self.directory / "AGENTS.md").mkdir()
        fallback = self.directory / "CLAUDE.md"
        fallback.write_text("备用", encoding="utf-8")
        with redirect_stderr(io.StringIO()) as errors:
            result = load_context_file(self.directory)
        self.assertEqual(result, {"path": str(fallback), "content": "备用"})
        self.assertEqual(errors.getvalue(), "")

    def test_uppercase_extension_is_supported(self):
        for name in ("AGENTS.MD", "CLAUDE.MD"):
            with self.subTest(name=name):
                folder = self.directory / name.split(".")[0]
                folder.mkdir()
                path = folder / name
                path.write_text("说明", encoding="utf-8")
                result = load_context_file(folder)
                self.assertEqual(Path(result["path"]), path)
                self.assertEqual(result["content"], "说明")

    def test_invalid_utf8_warns_and_uses_next_file(self):
        broken = self.directory / "AGENTS.override.md"
        broken.write_bytes(b"\xff")
        fallback = self.directory / "AGENTS.md"
        fallback.write_text("项目说明", encoding="utf-8")
        with redirect_stderr(io.StringIO()) as errors:
            result = load_context_file(self.directory)
        self.assertIn(str(broken), errors.getvalue())
        self.assertEqual(result, {"path": str(fallback), "content": "项目说明"})

    def test_does_not_search_parents_or_children(self):
        (self.directory.parent / "AGENTS.md").touch()
        child = self.directory / "src"
        child.mkdir()
        (child / "AGENTS.md").touch()
        self.assertIsNone(load_context_file(self.directory))
        self.assertIsNone(load_context_file(self.directory / "missing"))


class ProjectContextTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.user = self.root / "user"
        self.work = self.root / "work"
        self.app = self.work / "app"
        self.cwd = self.app / "src"
        self.user.mkdir()
        self.cwd.mkdir(parents=True)

        # 只读临时目录中的真实文件，避免机器上的祖先目录影响测试。
        def read_in_workspace(directory):
            if Path(directory).is_relative_to(self.root):
                return load_context_file(directory)
            return None

        self.enterContext(patch("water_agent.coding_agent.context.context_files.load_context_file", side_effect=read_in_workspace))

    def test_global_then_ancestors_then_current_directory(self):
        (self.user / "AGENTS.md").write_text("全局规范", encoding="utf-8")
        (self.work / "AGENTS.md").write_text("项目规范", encoding="utf-8")
        (self.app / "AGENTS.md").write_text("普通说明", encoding="utf-8")
        (self.app / "AGENTS.override.md").write_text("模块规范", encoding="utf-8")
        (self.cwd / "AGENTS.md").write_text("当前目录", encoding="utf-8")

        self.assertEqual(load_project_context_files(str(self.cwd), self.user), [
            {"path": str(self.user / "AGENTS.md"), "content": "全局规范"},
            {"path": str(self.work / "AGENTS.md"), "content": "项目规范"},
            {"path": str(self.app / "AGENTS.override.md"), "content": "模块规范"},
            {"path": str(self.cwd / "AGENTS.md"), "content": "当前目录"},
        ])

    def test_overlapping_user_directory_appears_once_at_the_front(self):
        for folder in (self.work, self.app, self.cwd):
            (folder / "AGENTS.md").write_text("相同内容", encoding="utf-8")
        for user_dir in (self.app, self.cwd):
            with self.subTest(user_dir=user_dir):
                files = load_project_context_files(self.cwd, str(user_dir))
                expected = [user_dir, self.work, self.cwd if user_dir == self.app else self.app]
                self.assertEqual([Path(item["path"]).parent for item in files], expected)

    def test_missing_levels_are_skipped_without_losing_parent(self):
        (self.work / "AGENTS.md").write_text("项目规范", encoding="utf-8")
        self.assertEqual(load_project_context_files(self.cwd, self.user), [
            {"path": str(self.work / "AGENTS.md"), "content": "项目规范"},
        ])

    def test_no_matches_ignores_siblings_and_descendants(self):
        for folder in (self.app / "other", self.cwd / "child"):
            folder.mkdir()
            (folder / "AGENTS.md").touch()
        self.assertEqual(load_project_context_files(self.cwd, self.user), [])


class RenderProjectContextTests(unittest.TestCase):
    def test_empty_list_produces_no_prompt(self):
        self.assertEqual(render_project_context([]), "")

    def test_preserves_input_order_empty_file_and_markdown(self):
        files = [
            {"path": "F:/user/AGENTS.md", "content": ""},
            {"path": "F:/work/AGENTS.md", "content": "  使用 <main> & Python\n"},
        ]
        self.assertEqual(render_project_context(files), (
            "<project_context>\nProject-specific instructions and guidelines:\n\n"
            '<project_instructions path="F:/user/AGENTS.md">\n\n</project_instructions>\n\n'
            '<project_instructions path="F:/work/AGENTS.md">\n'
            "  使用 <main> & Python\n\n</project_instructions>\n</project_context>"
        ))

    def test_escapes_special_characters_in_path(self):
        text = render_project_context([{"path": '/a&b/"demo"/AGENTS.md', "content": "先跑测试"}])
        self.assertIn('path="/a&amp;b/&quot;demo&quot;/AGENTS.md"', text)


class InitialPromptTests(unittest.TestCase):
    def setUp(self):
        self.cwd = Path(self.enterContext(TemporaryDirectory())).resolve()

    def test_relative_utf8_file_before_prompt(self):
        note = self.cwd / "note.txt"
        note.write_bytes("你好".encode("utf-8"))
        self.assertEqual(
            build_initial_prompt("总结一下", ["note.txt"], cwd=str(self.cwd)),
            f'<file name="{note.as_posix()}">\n你好\n</file>\n总结一下',
        )

    def test_keeps_argument_order_and_body_whitespace(self):
        first = self.cwd / "项目 说明.md"
        first.write_bytes("\ufeff  正文\r\n".encode("utf-8"))
        second = self.cwd / "a&b.py"
        second.write_bytes(b"if a < b: pass")
        (self.cwd / "empty").touch()
        result = build_initial_prompt(
            "比较", [str(first), "empty", second.name], cwd=self.cwd,
        )
        self.assertEqual(result, (
            f'<file name="{first.as_posix()}">\n  正文\r\n\n</file>\n'
            f'<file name="{self.cwd.as_posix()}/a&amp;b.py">\nif a < b: pass\n</file>\n比较'
        ))

    def test_no_attachments_or_only_empty_files_preserve_prompt(self):
        (self.cwd / "empty").touch()
        for paths in ([], ["empty"]):
            with self.subTest(paths=paths):
                self.assertEqual(build_initial_prompt("  你好\n", paths, cwd=self.cwd), "  你好\n")

    def test_bad_attachment_reports_path_instead_of_sending_partial_input(self):
        (self.cwd / "good").write_bytes(b"ok")
        (self.cwd / "folder").mkdir()
        (self.cwd / "invalid").write_bytes(b"\xff\xfe\xff")
        for name in ("missing", "folder", "invalid"):
            with self.subTest(name=name):
                with self.assertRaises((OSError, ValueError)) as caught:
                    build_initial_prompt("检查", ["good", name], cwd=self.cwd)
                self.assertIn(str(self.cwd / name), str(caught.exception))


class FileArgumentTests(unittest.TestCase):
    def setUp(self):
        self.cwd = Path(self.enterContext(TemporaryDirectory())).resolve()

    def test_mixed_files_preserve_references_and_image_order(self):
        gif = "R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=="
        binary = self.cwd / "first.bin"
        binary.write_bytes(base64.b64decode(gif))
        note = self.cwd / "note.png"
        note.write_bytes("\ufeff你好\r\n".encode("utf-8"))
        second = self.cwd / "a&b.jpg"
        second.write_bytes(b"\xff\xd8\xff\xe0")

        text, images = process_file_arguments([binary.name, note.name, str(second)], cwd=str(self.cwd))
        self.assertEqual(text, (
            f'<file name="{binary.as_posix()}"></file>\n'
            f'<file name="{note.as_posix()}">\n你好\r\n\n</file>\n'
            f'<file name="{self.cwd.as_posix()}/a&amp;b.jpg"></file>\n'
        ))
        self.assertEqual(images, [
            {"type": "image", "mime_type": "image/gif", "data": gif},
            {"type": "image", "mime_type": "image/jpeg", "data": "/9j/4A=="},
        ])

    def test_empty_files_and_no_files_have_no_parts(self):
        (self.cwd / "empty.gif").touch()
        for paths in ([], ["empty.gif"]):
            with self.subTest(paths=paths):
                self.assertEqual(process_file_arguments(paths, cwd=self.cwd), ("", []))

    def test_bad_data_after_image_reports_path(self):
        (self.cwd / "first.gif").write_bytes(b"GIF89a")
        bad = self.cwd / "bad.bin"
        bad.write_bytes(b"\xff\xfe\xff")
        with self.assertRaises(ValueError) as caught:
            process_file_arguments(["first.gif", bad.name], cwd=self.cwd)
        self.assertIn(str(bad), str(caught.exception))

    def test_text_helper_points_to_mixed_attachment_reader(self):
        (self.cwd / "demo.gif").write_bytes(b"GIF89a")
        with self.assertRaisesRegex(ValueError, "process_file_arguments"):
            build_initial_prompt("看图", ["demo.gif"], cwd=self.cwd)


class SystemPromptTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.user = root / "user"
        self.cwd = root / "work" / "app"
        self.project = self.cwd / ".water_agent"
        self.user.mkdir()
        self.project.mkdir(parents=True)

    def load(self, **options):
        return load_system_prompt_files(self.cwd, self.user, **options)

    def test_missing_files_do_not_search_parent_projects(self):
        parent = self.cwd.parent / ".water_agent"
        parent.mkdir()
        (parent / "SYSTEM.md").write_text("父项目", encoding="utf-8")
        self.assertEqual(self.load(project_trusted=True), (None, None))

    def test_untrusted_project_is_skipped_even_if_files_are_broken(self):
        for name in ("SYSTEM.md", "APPEND_SYSTEM.md"):
            (self.project / name).write_bytes(b"\xff")
            (self.user / name).write_text(name, encoding="utf-8-sig")
        self.assertEqual(self.load(), ("SYSTEM.md", "APPEND_SYSTEM.md"))
        self.assertEqual(self.load(project_trusted=1), ("SYSTEM.md", "APPEND_SYSTEM.md"))

    def test_trusted_project_selects_each_file_independently(self):
        (self.user / "SYSTEM.md").write_text("用户基础", encoding="utf-8")
        (self.user / "APPEND_SYSTEM.md").write_text("用户补充", encoding="utf-8")
        base = self.project / "SYSTEM.md"
        base.write_text("项目基础", encoding="utf-8-sig")
        self.assertEqual(self.load(project_trusted=True), ("项目基础", "用户补充"))
        (self.project / "APPEND_SYSTEM.md").write_text("项目补充", encoding="utf-8")
        self.assertEqual(self.load(project_trusted=True), ("项目基础", "项目补充"))
        base.unlink()
        self.assertEqual(self.load(project_trusted=True), ("用户基础", "项目补充"))

    def test_empty_project_file_shadows_user_file(self):
        (self.user / "SYSTEM.md").write_text("用户基础", encoding="utf-8")
        (self.project / "SYSTEM.md").touch()
        self.assertEqual(self.load(project_trusted=True), ("", None))

    def test_build_prompt_skips_empty_sections(self):
        self.assertEqual(build_system_prompt("", None, []), "")
        self.assertEqual(build_system_prompt(None, "补充", []), "<addendum>\n补充\n</addendum>")

    def test_long_inline_prompt_is_not_required_to_be_a_valid_path(self):
        text = "逐行检查\n" * 1000
        self.assertEqual(self.load(system_prompt=text), (text, None))
