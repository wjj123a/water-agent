"""用同一个 Python 函数提供本地 /count 命令和模型工具。"""

from water_agent import ExtensionAPI


def register(api: ExtensionAPI) -> None:
    def count(text: str) -> str:
        return str(len(text))

    async def count_chars(text: str) -> list[dict]:
        return [{"type": "text", "text": count(text)}]

    api.register_command("count", count)
    api.register_tool(
        {
            "name": "count_chars",
            "description": "精确统计字符串的 Unicode 码点数，包括空格和标点。",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
        count_chars,
    )
