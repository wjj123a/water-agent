from copy import deepcopy
from pathlib import Path

from water_agent.tools.bash import BASH_TOOL_DEFINITION, create_bash_tool
from water_agent.tools.edit import EDIT_TOOL_DEFINITION, create_edit_tool
from water_agent.tools.find import FIND_TOOL_DEFINITION, create_find_tool
from water_agent.tools.grep import GREP_TOOL_DEFINITION, create_grep_tool
from water_agent.tools.ls import LS_TOOL_DEFINITION, create_ls_tool
from water_agent.tools.powershell import POWERSHELL_TOOL_DEFINITION, create_powershell_tool
from water_agent.tools.read import READ_TOOL_DEFINITION, create_read_tool
from water_agent.tools.write import WRITE_TOOL_DEFINITION, create_write_tool

_WORKSPACE_TOOLS = (
    (READ_TOOL_DEFINITION, create_read_tool),
    (LS_TOOL_DEFINITION, create_ls_tool),
    (FIND_TOOL_DEFINITION, create_find_tool),
    (GREP_TOOL_DEFINITION, create_grep_tool),
    (WRITE_TOOL_DEFINITION, create_write_tool),
    (EDIT_TOOL_DEFINITION, create_edit_tool),
    (POWERSHELL_TOOL_DEFINITION, create_powershell_tool),
    (BASH_TOOL_DEFINITION, create_bash_tool),
)

BUILTIN_TOOL_NAMES = frozenset(definition["name"] for definition, _ in _WORKSPACE_TOOLS)


def create_workspace_tools(
        cwd: str | Path,
        enabled_tools: list[str] | None = None,
):
    tools = {}
    tool_definitions = []

    for definition, factory in _WORKSPACE_TOOLS:
        if enabled_tools is None or definition["name"] in enabled_tools:
            tools[definition["name"]] = factory(cwd)
            tool_definitions.append(deepcopy(definition))

    return tools, tool_definitions
