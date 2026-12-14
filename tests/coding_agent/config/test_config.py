import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from water_agent.coding_agent.config.settings import load_settings, load_settings_file, merge_settings
from water_agent.coding_agent.tools.registry import create_workspace_tools


class MergeSettingsTests(unittest.TestCase):
    def setUp(self):
        self.user = {
            "model_name": "user-model",
            "base_url": "https://example.invalid/v1",
            "enabled_tools": ["read", "ls"],
        }
        self.project = {"model_name": "project-model", "enabled_tools": ["read"]}
        self.cli = {"model_name": "cli-model", "base_url": None, "enabled_tools": None}

    def test_trusted_layers_override_only_supplied_fields(self):
        result = merge_settings(self.user, self.project, self.cli, project_trusted=True)
        self.assertEqual(result, {
            "model_name": "cli-model",
            "base_url": "https://example.invalid/v1",
            "enabled_tools": ["read"],
        })

    def test_project_is_ignored_by_default_and_cannot_grant_itself_trust(self):
        self.project.update(project_trusted=True, base_url="https://project.invalid/v1")
        self.assertEqual(merge_settings(self.user, self.project, {}), self.user)
        self.assertEqual(
            merge_settings(self.user, self.project, self.cli, project_trusted=False),
            {**self.user, "model_name": "cli-model"},
        )

    def test_project_model_applies_when_cli_model_is_unspecified(self):
        result = merge_settings(self.user, self.project, {"model_name": None}, project_trusted=True)
        self.assertEqual(result["model_name"], "project-model")

    def test_only_boolean_true_can_enable_project_merge(self):
        for value in ("false", "true", 1):
            with self.subTest(project_trusted=value):
                result = merge_settings(self.user, self.project, {}, project_trusted=value)
                self.assertEqual(result, self.user)

    def test_absent_and_none_values_do_not_invent_defaults(self):
        self.assertEqual(merge_settings({}, {}, {}), {})
        result = merge_settings(
            {"model_name": None}, {"base_url": None}, {"enabled_tools": None}, project_trusted=True
        )
        self.assertEqual(result, {})

    def test_no_tools_overrides_lower_layers_in_the_registry(self):
        cli = {"enabled_tools": []}
        result = merge_settings(self.user, self.project, cli, project_trusted=True)
        self.assertEqual(result["enabled_tools"], [])
        with TemporaryDirectory() as cwd:
            self.assertEqual(create_workspace_tools(cwd, result["enabled_tools"]), ({}, []))

    def test_tool_lists_are_replaced_without_mutating_or_aliasing_inputs(self):
        for layer, name in enumerate(("read", "ls", "grep")):
            with self.subTest(layer=layer):
                inputs = [
                    {"enabled_tools": ["read"]},
                    {"enabled_tools": ["ls"]} if layer >= 1 else {},
                    {"enabled_tools": ["grep"]} if layer >= 2 else {},
                ]
                original = deepcopy(inputs)
                result = merge_settings(*inputs, project_trusted=True)
                self.assertEqual(result, {"enabled_tools": [name]})
                result["enabled_tools"].append("write")
                self.assertEqual(inputs, original)


class LoadSettingsTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.user_dir = self.home / ".water_agent"
        self.cwd = self.home / "project space"
        self.user_file = self.user_dir / "settings.json"
        self.project_file = self.cwd / ".water_agent" / "settings.json"
        self.user_dir.mkdir()
        self.project_file.parent.mkdir(parents=True)

    def test_missing_files_leave_cli_settings_intact(self):
        self.assertEqual(load_settings_file(self.user_file), {})
        cli = {"enabled_tools": []}
        self.assertEqual(load_settings(self.cwd, cli, project_trusted=True, user_dir=self.user_dir), cli)
        self.assertFalse(self.user_file.exists())
        self.assertFalse(self.project_file.exists())

    def test_default_user_directory_and_utf8(self):
        self.user_file.write_text('{"model_name":"用户模型","enabled_tools":[]}', encoding="utf-8")
        with patch.object(Path, "home", return_value=self.home):
            settings = load_settings(str(self.cwd), {})
        self.assertEqual(settings, {"model_name": "用户模型", "enabled_tools": []})

    def test_invalid_json_and_non_object_roots_report_the_file(self):
        for content in ('{"model_name":', '[]', 'null', '"model"', '42'):
            with self.subTest(content=content):
                self.user_file.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError) as error:
                    load_settings_file(self.user_file)
                self.assertIn(str(self.user_file), str(error.exception))

    def test_untrusted_project_file_is_skipped_before_parsing(self):
        self.user_file.write_text('{"model_name":"user"}', encoding="utf-8")
        self.project_file.write_text("{broken", encoding="utf-8")
        self.assertEqual(load_settings(self.cwd, {}, user_dir=self.user_dir), {"model_name": "user"})
        with self.assertRaises(ValueError) as error:
            load_settings(self.cwd, {}, user_dir=self.user_dir, project_trusted=True)
        self.assertIn(str(self.project_file), str(error.exception))

    def test_trusted_project_inherits_null_and_cli_overrides_model(self):
        self.user_file.write_text(
            '{"model_name":"user","base_url":"https://example.invalid/v1","enabled_tools":["ls"]}',
            encoding="utf-8",
        )
        self.project_file.write_text(
            '{"model_name":"project","base_url":null,"enabled_tools":["read"]}', encoding="utf-8"
        )
        settings = load_settings(
            self.cwd, {"model_name": "cli", "enabled_tools": None},
            project_trusted=True, user_dir=str(self.user_dir),
        )
        self.assertEqual(settings, {
            "model_name": "cli", "base_url": "https://example.invalid/v1", "enabled_tools": ["read"],
        })

    def test_non_boolean_trust_skips_project_file_before_parsing(self):
        self.project_file.write_text("{broken", encoding="utf-8")
        for value in ("false", "true", 1):
            with self.subTest(project_trusted=value):
                settings = load_settings(self.cwd, {}, user_dir=self.user_dir, project_trusted=value)
                self.assertEqual(settings, {})

    def test_invalid_fields_report_the_file_and_key(self):
        for key, value in (
            ("model_name", 42),
            ("base_url", False),
            ("enabled_tools", "read"),
            ("enabled_tools", ["read", 42]),
        ):
            with self.subTest(key=key, value=value):
                self.user_file.write_text(json.dumps({key: value}), encoding="utf-8")
                with self.assertRaises(ValueError) as error:
                    load_settings_file(self.user_file)
                self.assertIn(str(self.user_file), str(error.exception))
                self.assertIn(key, str(error.exception))

    def test_model_inputs_are_validated_per_model(self):
        valid = {"model_inputs": {"demo": ["text", "image"], "other": ["text"]}}
        self.user_file.write_text(json.dumps(valid), encoding="utf-8")
        self.assertEqual(load_settings_file(self.user_file), valid)
        for invalid in ([], {"": ["text"]}, {"demo": "text,image"}, {"demo": ["text", "video"]}):
            with self.subTest(invalid=invalid):
                self.user_file.write_text(json.dumps({"model_inputs": invalid}), encoding="utf-8")
                with self.assertRaises(ValueError) as caught:
                    load_settings_file(self.user_file)
                self.assertIn(str(self.user_file), str(caught.exception))
                self.assertIn("model_inputs", str(caught.exception))
