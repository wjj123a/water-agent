from water_agent.coding_agent.resources.prompt_templates import PromptTemplate, expand_prompt_template
from water_agent.coding_agent.resources.skills import Skill, expand_skill_command


def expand_user_input(text: str, skills: dict[str, Skill], templates: dict[str, PromptTemplate]) -> str:
    """只解释原始输入的一条命令，模板生成的文本不再触发技能或其他命令。"""
    if text.startswith("/skill:"):
        return expand_skill_command(text, skills)
    return expand_prompt_template(text, templates)
