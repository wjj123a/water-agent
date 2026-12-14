"""提供无需请求模型的本地学习指南。"""

from water_agent import ExtensionAPI


def register(api: ExtensionAPI) -> None:
    def lesson(topic: str) -> str:
        subject = topic or "async with"
        return f'输入 /teach "{subject}" 学习概念，或输入 /skill:trace-code {subject} 追踪示例。'

    api.register_command("lesson", lesson)
