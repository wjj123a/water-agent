import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.coding_agent.config.settings import load_settings
from water_agent.coding_agent.config.trust import load_trust_file, resolve_project_trust


class TrustFileTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.path = root / "trust.json"
        self.project = root / "工作区" / "app"
        self.child = self.project / "src"
        self.child.mkdir(parents=True)

    def write_records(self, records):
        self.path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    def assert_invalid_file(self):
        with self.assertRaises(ValueError) as caught:
            load_trust_file(self.path)
        self.assertIn(str(self.path), str(caught.exception))

    def test_missing_file_returns_empty_dict(self):
        self.assertEqual(load_trust_file(self.path), {})

    def test_utf8_records_preserve_all_three_decisions(self):
        records = {str(self.project.parent): True, str(self.project): False, str(self.child): None}
        self.write_records(records)
        self.assertEqual(load_trust_file(self.path), records)

    def test_loaded_denial_overrides_parent_allow(self):
        self.write_records({str(self.project.parent): True, str(self.project): False})
        decisions = load_trust_file(self.path)
        self.assertIs(resolve_project_trust(self.child, decisions), False)

    def test_malformed_json_reports_file_path(self):
        self.path.write_text("{", encoding="utf-8")
        self.assert_invalid_file()

    def test_non_object_reports_file_path(self):
        self.write_records([])
        self.assert_invalid_file()

    def test_relative_key_reports_file_path(self):
        self.write_records({"relative": True})
        self.assert_invalid_file()

    def test_invalid_decision_reports_file_path(self):
        for invalid in ("false", 0, 1, [], {}):
            with self.subTest(value=invalid):
                self.write_records({str(self.project): invalid})
                self.assert_invalid_file()


class ProjectTrustTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.user_dir = root / "user"
        self.project = root / "work" / "app"
        self.child = self.project / "src"
        self.child.mkdir(parents=True)

    def test_override_wins_in_both_directions_without_saving(self):
        for choice in (True, False):
            with self.subTest(choice=choice):
                decisions = {str(self.project): not choice}
                self.assertIs(resolve_project_trust(self.project, decisions, override=choice), choice)
                self.assertEqual(decisions, {str(self.project): not choice})

    def test_nearest_boolean_wins_and_none_inherits(self):
        decisions = {str(self.project.parent): True, str(self.project): False}
        self.assertIs(resolve_project_trust(str(self.child), decisions), False)
        decisions[str(self.child)] = True
        self.assertIs(resolve_project_trust(self.child, decisions), True)
        decisions[str(self.project)] = None
        self.assertIs(resolve_project_trust(self.project, decisions), True)

    def test_no_record_or_similar_prefix_does_not_grant_trust(self):
        self.assertIs(resolve_project_trust(self.project, {}), False)
        sibling = self.project.parent / "app-copy"
        sibling.mkdir()
        decisions = {str(self.project): True}
        self.assertIs(resolve_project_trust(sibling, decisions), False)
        self.assertIs(resolve_project_trust(self.project / ".." / sibling.name, decisions), False)

    def test_non_boolean_values_and_relative_records_are_rejected(self):
        for invalid in ("false", "true", 0, 1):
            with self.subTest(value=invalid):
                with self.assertRaises(ValueError):
                    resolve_project_trust(self.project, {}, override=invalid)
                with self.assertRaises(ValueError):
                    resolve_project_trust(self.project, {str(self.project): invalid})
        with self.assertRaises(ValueError):
            resolve_project_trust(self.project, {".": True})

    def test_decision_controls_project_file_loading(self):
        self.user_dir.mkdir()
        (self.user_dir / "settings.json").write_text('{"model_name":"user"}', encoding="utf-8")
        folder = self.project / ".water_agent"
        folder.mkdir()
        (folder / "settings.json").write_text('{"model_name":"project"}', encoding="utf-8")
        for choice, expected in ((True, "project"), (False, "user"), (None, "user")):
            with self.subTest(choice=choice):
                trusted = resolve_project_trust(self.project, {str(self.project.parent): choice})
                settings = load_settings(self.project, {}, project_trusted=trusted, user_dir=self.user_dir)
                self.assertEqual(settings, {"model_name": expected})
