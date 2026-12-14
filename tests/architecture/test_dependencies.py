"""用源码依赖和干净解释器验证三个包可独立导入。"""

import ast
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "water_agent"
LAYERS = {"ai": {"ai"}, "agent": {"ai", "agent"}, "coding_agent": {"ai", "agent", "coding_agent"}}


def imports(source: Path):
    package = ".".join(source.parent.relative_to(ROOT).parts)
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        if isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node.lineno, base + "." + alias.name


class ArchitectureTests(unittest.TestCase):
    def test_package_root(self):
        self.assertEqual({p.name for p in PACKAGE.glob("*.py")}, {"__init__.py", "__main__.py"})
        self.assertEqual({p.name for p in PACKAGE.iterdir() if (p / "__init__.py").exists()}, set(LAYERS))

    def test_layers_and_ui_dependencies(self):
        for layer, allowed in LAYERS.items():
            files = list((PACKAGE / layer).rglob("*.py"))
            self.assertTrue(files, layer)
            for file in files:
                for line, name in imports(file):
                    if name.split(".")[0] != "water_agent":
                        continue
                    detail = f"{file.relative_to(ROOT)}:{line} -> {name}"
                    self.assertIn(name.split(".")[1] if "." in name else "", allowed, detail)
                    parts = file.relative_to(PACKAGE).parts
                    if name.startswith("water_agent.coding_agent.modes."):
                        self.assertTrue("modes" in parts or parts[-1] in {"main.py", "cli.py"}, detail)
                    for mode in ("gui", "tui"):
                        target = "water_agent.coding_agent.modes." + mode
                        if name == target or name.startswith(target + "."):
                            self.assertTrue(
                                mode in parts or parts[-1] in {"main.py", "cli.py"} or "interactive" in parts,
                                detail,
                            )

    def test_isolated_imports(self):
        for module, excluded in [
            ("ai", ("agent", "coding_agent")),
            ("agent", ("coding_agent",)),
            ("coding_agent.modes.gui", ("coding_agent.modes.tui",)),
            ("coding_agent.modes.tui", ("coding_agent.modes.gui",)),
        ]:
            with self.subTest(module=module):
                code = (
                    f"import sys, water_agent.{module}\n"
                    f"assert not any('water_agent.'+p in sys.modules for p in {excluded!r})"
                )
                result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))

    def test_public_sdk(self):
        import water_agent
        from water_agent import coding_agent
        from water_agent.ai import ModelSpec

        self.assertIs(water_agent.create_agent, coding_agent.create_agent)
        self.assertIs(water_agent.Agent, coding_agent.Agent)
        self.assertIs(water_agent.ModelSpec, ModelSpec)
        expected = {
            "Agent",
            "AgentResult",
            "ContextBudget",
            "ContextBudgetExceeded",
            "SummaryError",
            "create_agent",
            "Skill",
            "discover_skills",
            "load_skill_body",
            "PromptTemplate",
            "discover_prompt_templates",
            "expand_prompt_template",
            "ExtensionAPI",
            "McpServer",
            "load_mcp_config",
            "report_tool_progress",
            "ModelSpec",
            "ApiKeyCredential",
            "AuthStorage",
            "CredentialResolver",
            "OAuthCredential",
            "ModelOptions",
            "RetryPolicy",
            "TokenPrices",
        }
        self.assertEqual(set(water_agent.__all__), expected)
        for name in expected:
            self.assertIsNotNone(getattr(water_agent, name))
