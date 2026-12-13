import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


def run_package(*args):
    return subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "water_agent", *args],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        encoding="utf-8",
        timeout=15,
    )


class PackageEntryTests(unittest.TestCase):
    def test_help_lists_cli_options(self):
        result = run_package("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("python -m water_agent", result.stdout)
        self.assertIn("--model", result.stdout)
        self.assertIn("--cwd", result.stdout)
        self.assertIn("--interactive", result.stdout)
        self.assertIn("--stream", result.stdout)
        self.assertIn("--no-stream", result.stdout)

    def test_missing_prompt_is_a_usage_error(self):
        result = run_package()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("prompt", result.stderr)

    def test_module_propagates_failure_returned_by_main(self):
        with TemporaryDirectory() as cwd:
            result = run_package("读取附件", "@missing.txt", "--cwd", cwd)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("missing.txt", result.stderr)
        self.assertEqual(result.stdout, "")
