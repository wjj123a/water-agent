"""Water Agent 编码助手。"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from water_agent.agent.result import AgentResult as AgentResult
    from water_agent.agent.tools.progress import report_tool_progress as report_tool_progress
    from water_agent.ai.auth import ApiKeyCredential as ApiKeyCredential
    from water_agent.ai.auth import OAuthCredential as OAuthCredential
    from water_agent.ai.models import ModelSpec as ModelSpec
    from water_agent.ai.options import ModelOptions as ModelOptions
    from water_agent.ai.usage import TokenPrices as TokenPrices
    from water_agent.coding_agent.compaction import ContextBudget as ContextBudget
    from water_agent.coding_agent.compaction import ContextBudgetExceeded as ContextBudgetExceeded
    from water_agent.coding_agent.compaction import SummaryError as SummaryError
    from water_agent.coding_agent.core.model_requests import RetryPolicy as RetryPolicy
    from water_agent.coding_agent.extensions import ExtensionAPI as ExtensionAPI
    from water_agent.coding_agent.mcp.config import McpServer as McpServer
    from water_agent.coding_agent.mcp.config import load_mcp_config as load_mcp_config
    from water_agent.coding_agent.models import AuthStorage as AuthStorage
    from water_agent.coding_agent.models import CredentialResolver as CredentialResolver
    from water_agent.coding_agent.resources.prompt_templates import PromptTemplate as PromptTemplate
    from water_agent.coding_agent.resources.prompt_templates import (
        discover_prompt_templates as discover_prompt_templates,
    )
    from water_agent.coding_agent.resources.prompt_templates import (
        expand_prompt_template as expand_prompt_template,
    )
    from water_agent.coding_agent.resources.skills import Skill as Skill
    from water_agent.coding_agent.resources.skills import discover_skills as discover_skills
    from water_agent.coding_agent.resources.skills import load_skill_body as load_skill_body
    from water_agent.coding_agent.sdk import Agent as Agent
    from water_agent.coding_agent.sdk import create_agent as create_agent

_EXPORTS = {
    "AgentResult": "water_agent.agent.result",
    "ContextBudget": "water_agent.coding_agent.compaction",
    "ContextBudgetExceeded": "water_agent.coding_agent.compaction",
    "SummaryError": "water_agent.coding_agent.compaction",
    "ExtensionAPI": "water_agent.coding_agent.extensions",
    "McpServer": "water_agent.coding_agent.mcp.config",
    "load_mcp_config": "water_agent.coding_agent.mcp.config",
    "PromptTemplate": "water_agent.coding_agent.resources.prompt_templates",
    "discover_prompt_templates": "water_agent.coding_agent.resources.prompt_templates",
    "expand_prompt_template": "water_agent.coding_agent.resources.prompt_templates",
    "ApiKeyCredential": "water_agent.ai.auth",
    "OAuthCredential": "water_agent.ai.auth",
    "AuthStorage": "water_agent.coding_agent.models",
    "CredentialResolver": "water_agent.coding_agent.models",
    "ModelSpec": "water_agent.ai.models",
    "RetryPolicy": "water_agent.coding_agent.core.model_requests",
    "ModelOptions": "water_agent.ai.options",
    "TokenPrices": "water_agent.ai.usage",
    "Agent": "water_agent.coding_agent.sdk",
    "create_agent": "water_agent.coding_agent.sdk",
    "Skill": "water_agent.coding_agent.resources.skills",
    "discover_skills": "water_agent.coding_agent.resources.skills",
    "load_skill_body": "water_agent.coding_agent.resources.skills",
    "report_tool_progress": "water_agent.agent.tools.progress",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    """只在使用具体能力时加载其依赖，导入低层包不启动应用。"""
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
