import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.coding_agent.tools.registry import create_workspace_tools


class ToolRegistryTests(unittest.IsolatedAsyncioTestCase):
    def test_default_registers_all_workspace_tools(self):
        with TemporaryDirectory() as directory:
            tools, definitions = create_workspace_tools(directory)

        expected = {"read", "ls", "find", "grep", "write", "edit", "powershell", "bash"}
        self.assertEqual(set(tools), expected)
        self.assertCountEqual([definition["name"] for definition in definitions], expected)

    async def test_selected_tools_match_model_definitions_and_use_workspace(self):
        enabled = ["read", "ls", "grep"]
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "note.txt").write_text("你好", encoding="utf-8")
            tools, definitions = create_workspace_tools(workspace, enabled_tools=enabled)

            self.assertCountEqual(tools, enabled)
            self.assertCountEqual([definition["name"] for definition in definitions], enabled)
            result = await tools["read"](path="note.txt")

        self.assertEqual(result, [{"type": "text", "text": "你好"}])

    def test_empty_list_disables_all_tools(self):
        with TemporaryDirectory() as directory:
            self.assertEqual(create_workspace_tools(directory, enabled_tools=[]), ({}, []))
