import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from water_agent.coding_agent.tools.shell.bash import resolve_bash_path


class BashPathTests(unittest.TestCase):
    def test_explicit_path_accepts_strings_and_paths(self):
        with TemporaryDirectory() as directory:
            executable = Path(directory) / "my bash" / "bash.exe"
            executable.parent.mkdir()
            executable.touch(mode=0o755)
            for value in (executable, str(executable)):
                with self.subTest(value=value):
                    self.assertEqual(resolve_bash_path(value), executable)

    def test_invalid_explicit_path_does_not_fall_back(self):
        with TemporaryDirectory() as directory:
            for value in (Path(directory), Path(directory) / "missing.exe"):
                with self.subTest(value=value), self.assertRaises(FileNotFoundError) as error:
                    resolve_bash_path(value)
                self.assertIn(str(value), str(error.exception))


@unittest.skipUnless(sys.platform == "win32", "Windows Git Bash discovery")
class WindowsBashPathTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.program_files = self.root / "Program Files"
        self.x86 = self.root / "Program Files (x86)"
        self.enterContext(patch.dict(os.environ, {
            "ProgramFiles": str(self.program_files),
            "ProgramFiles(x86)": str(self.x86),
        }))
        self.git = self.make_file("custom Git/cmd/git.exe")
        self.launcher = self.make_file("Windows/System32/bash.exe")
        self.on_path = {"git.exe": str(self.git), "bash.exe": str(self.launcher)}
        self.enterContext(patch("shutil.which", side_effect=self.on_path.get))
        self.run = self.enterContext(patch("subprocess.run"))

    def make_file(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def test_standard_installations_precede_git_query(self):
        second = self.make_file("Program Files (x86)/Git/bin/bash.exe")
        self.assertEqual(resolve_bash_path(), second)
        first = self.make_file("Program Files/Git/bin/bash.exe")
        self.assertEqual(resolve_bash_path(), first)
        self.run.assert_not_called()

    def test_git_outside_program_files_precedes_wsl_launcher(self):
        sh = self.make_file("custom Git/usr/bin/sh.exe")
        expected = self.make_file("custom Git/bin/bash.exe")
        self.run.return_value = subprocess.CompletedProcess([], 0, sh.as_posix() + "\n")
        self.assertEqual(resolve_bash_path(), expected)
        args, kwargs = self.run.call_args
        self.assertEqual(list(map(str, args[0])), [str(self.git), "var", "GIT_SHELL_PATH"])
        self.assertEqual(kwargs["timeout"], 5)

    def test_failed_or_unusable_git_queries_fall_back_to_path(self):
        missing = self.root / "incomplete/usr/bin/sh.exe"
        unexpected = self.make_file("other/usr/bin/not-sh.exe")
        self.make_file("other/bin/bash.exe")
        for outcome in (
            subprocess.CompletedProcess([], 1, ""),
            subprocess.CompletedProcess([], 0, str(unexpected)),
            subprocess.CompletedProcess([], 0, str(missing)),
            subprocess.TimeoutExpired("git", 5),
            OSError("git unavailable"),
        ):
            with self.subTest(outcome=outcome):
                self.run.side_effect = [outcome]
                self.assertEqual(resolve_bash_path(), self.launcher)

    def test_path_fallback_and_no_bash_found(self):
        del self.on_path["git.exe"]
        self.assertEqual(resolve_bash_path(), self.launcher)
        self.on_path.clear()
        with self.assertRaisesRegex(FileNotFoundError, "(?i)bash"):
            resolve_bash_path()
        self.run.assert_not_called()
