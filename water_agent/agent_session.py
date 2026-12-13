from collections.abc import Callable

from water_agent.agent.loop import run_agent


class AgentSession:
    def __init__(
        self,
        model,
        tools,
        *,
        system_prompt: str | None = None,
        tool_definitions: list[dict] | None = None,
    ):
        self.model = model
        self.tools = tools
        self.tool_definitions = tool_definitions
        self.messages: list[dict] = []

        if system_prompt:
            self.messages.append({
                "role": "system",
                "content": [
                    {"type": "text", "text": system_prompt}
                ],
            })

    async def prompt(
        self,
        text: str,
        *,
        images: list[dict[str, str]] | None = None,
        on_event: Callable[[dict], None] | None = None,
        stream_text: bool = True,
    ) -> list[dict]:
        content = [{"type": "text", "text": text}]
        if images:
            content.extend(images)
        a:int
        user = {
            "role": "user",
            "content": content,
        }

        history = await run_agent(
            [*self.messages, user],
            self.model,
            self.tools,
            tool_definitions=self.tool_definitions,
            on_event=on_event,
            stream_text=stream_text,
        )

        self.messages = history

        return history
