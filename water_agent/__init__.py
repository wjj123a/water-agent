"""Water Agent 编码助手。"""

from water_agent.agent.result import AgentResult
from water_agent.compaction import ContextBudget, ContextBudgetExceeded, SummaryError
from water_agent.extensions import ExtensionAPI
from water_agent.mcp import McpServer, load_mcp_config
from water_agent.prompt_templates import PromptTemplate, discover_prompt_templates, expand_prompt_template
from water_agent.providers.auth import ApiKeyCredential, AuthStorage, CredentialResolver, OAuthCredential
from water_agent.providers.model_registry import ModelSpec
from water_agent.model_requests import RetryPolicy
from water_agent.providers.options import ModelOptions
from water_agent.usage import TokenPrices
from water_agent.sdk import Agent, create_agent
from water_agent.skills import Skill, discover_skills, load_skill_body
from water_agent.tools.progress import report_tool_progress

__all__ = [
    "Agent", "AgentResult", "ContextBudget", "ContextBudgetExceeded", "SummaryError", "create_agent",
    "Skill", "discover_skills", "load_skill_body",
    "PromptTemplate", "discover_prompt_templates", "expand_prompt_template",
    "ExtensionAPI", "McpServer", "load_mcp_config", "report_tool_progress", "ModelSpec",
    "ApiKeyCredential", "AuthStorage", "CredentialResolver", "OAuthCredential",
    "ModelOptions", "RetryPolicy", "TokenPrices",
]
