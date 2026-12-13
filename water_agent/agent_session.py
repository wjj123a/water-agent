from collections import deque
from collections.abc import Awaitable, Callable

from water_agent.agent.loop import run_agent


class AgentSession:
    def __init__(
        self,
        model,
        tools,
        *,
        model_name: str | None = None,
        resolve_model: Callable[[str, bool], Callable[..., Awaitable[dict]]] | None = None,
        system_prompt: str | None = None,
        tool_definitions: list[dict] | None = None,
    ):
        self.model = model
        self.model_name = model_name
        self._resolve_model = resolve_model
        self.tools = tools
        self.tool_definitions = tool_definitions
        self._system_prompt = system_prompt
        self._running = False
        self._steering: deque[dict] = deque()
        self._follow_ups: deque[dict] = deque()
        self.reset()

    @staticmethod
    def _user_message(text: str, images: list[dict[str, str]] | None = None) -> dict:
        content = [{"type": "text", "text": text}]
        if images:
            content.extend(images)
        return {"role": "user", "content": content}

    def steer(self, text: str) -> None:
        """排入一条引导消息，在下一次请求模型前优先取用。"""
        self._steering.append(self._user_message(text))

    def follow_up(self, text: str) -> None:
        """排入一条后续任务，等工具调用和引导消息处理完再取用。"""
        self._follow_ups.append(self._user_message(text))

    def _take_steering(self) -> dict | None:
        return self._steering.popleft() if self._steering else None

    def _take_follow_up(self) -> dict | None:
        return self._follow_ups.popleft() if self._follow_ups else None

    def _clear_queues(self) -> None:
        self._steering.clear()
        self._follow_ups.clear()

    def set_model(self, name: str) -> None:
        if self._running:
            raise RuntimeError("请等待当前回复结束后再切换模型")
        if self._resolve_model is None:
            raise RuntimeError("当前会话没有配置模型选择器")

        name = name.strip()
        if not name:
            raise ValueError("模型名不能为空")
        if name == self.model_name:
            return

        require_images = any(
            block["type"] == "image"
            for message in self.messages
            if message["role"] == "user"
            for block in message["content"]
        )
        selected = self._resolve_model(name, require_images)
        self.model = selected
        self.model_name = name

    def reset(self) -> None:
        """开始新对话，保留初始系统提示词和当前模型、工具配置。"""
        if self._running:
            raise RuntimeError("请等待当前回复结束后再新建会话")

        self._clear_queues()
        self.messages: list[dict] = []
        if self._system_prompt:
            self.messages.append({
                "role": "system",
                "content": [{"type": "text", "text": self._system_prompt}],
            })

    async def prompt(
        self,
        text: str,
        *,
        images: list[dict[str, str]] | None = None,
        on_event: Callable[[dict], None] | None = None,
        stream_text: bool = True,
    ) -> list[dict]:
        if self._running:
            raise RuntimeError("当前会话正在处理上一条输入，请使用 steer() 或 follow_up() 排队")

        user = self._user_message(text, images)
        self._running = True
        try:
            self.messages = await run_agent(
                [*self.messages, user],
                self.model,
                self.tools,
                tool_definitions=self.tool_definitions,
                on_event=on_event,
                stream_text=stream_text,
                get_steering_message=self._take_steering,
                get_follow_up_message=self._take_follow_up,
            )
            return self.messages
        finally:
            self._clear_queues()
            self._running = False
