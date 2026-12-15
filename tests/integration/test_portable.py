import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from scripts.build_windows import bundle_packages, package
from scripts.windows.launcher import main


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.folder = self.root / "WaterAgent"
        self.folder.mkdir()
        (self.folder / "WaterAgent.exe").write_bytes(b"fixture")
        static = self.folder / "_internal/water_agent/coding_agent/modes/gui/static"
        for name in ("index.html", "js/app.js", "css/app.css"):
            path = static / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text("ok")

    def test_launch_without_console_uses_user_workspace(self):
        home = self.root / "home"
        with patch.object(Path, "home", return_value=home), patch.object(sys, "stdin", None), \
                patch.object(sys, "stdout", None), patch("water_agent.coding_agent.main.main", return_value=0) as start:
            self.assertEqual(main(), 0)
        work = home / "WaterAgentWorkspace"
        self.assertTrue(work.is_dir())
        start.assert_called_once_with(["--gui", "--cwd", str(work)])
        self.assertFalse((self.folder / ".water_agent").exists())

    def test_package_excludes_siblings_and_verifies_checksum(self):
        (self.root / "auth.json").write_text("test-private")
        out = self.root / "dist"
        archive = package(self.folder, out)
        with ZipFile(archive) as bundle:
            self.assertIn("WaterAgent/WaterAgent.exe", bundle.namelist())
            self.assertFalse(any("auth.json" in f for f in bundle.namelist()))
        self.assertEqual((out / "SHA256SUMS.txt").read_text().strip(),
                         hashlib.sha256(archive.read_bytes()).hexdigest() + "  " + archive.name)

    def test_package_refuses_user_data_or_source_trees(self):
        for name in (".water_agent/gui.json", "examples/demo.py", "tests/test.py", "auth.json",
                     "sessions/resume.jsonl", "_internal/providers.json", ".env", "trust.json"):
            with self.subTest(path=name):
                path = self.folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("private")
                with self.assertRaises(ValueError):
                    package(self.folder, self.root / "dist")
                path.unlink()

    def test_missing_gui_resources_fail_the_build(self):
        (self.folder / "_internal/water_agent/coding_agent/modes/gui/static/index.html").unlink()
        with self.assertRaises(ValueError):
            package(self.folder, self.root / "dist")

    def test_bundled_packages_are_available_but_have_no_project_settings(self):
        bundle_packages(self.folder)
        archive = package(self.folder, self.root / "dist")
        with ZipFile(archive) as z:
            base = "WaterAgent/_internal/bundled-packs/"
            for name in ("ecommerce", "study"):
                self.assertIn(base + name + "/water-package.json", z.namelist())
            self.assertIn(base + "ecommerce/extensions/shop.py", z.namelist())
            self.assertFalse(any(".water_agent" in path for path in z.namelist()))
