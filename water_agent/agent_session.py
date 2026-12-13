from collections import deque
from collections.abc import Awaitable, Callable

from water_agent.agent.loop import run_agent
from water_agent.session_store import SessionStore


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
        store_factory: Callable[[], SessionStore] | None = None,
        initial_store: SessionStore | None = None,
    ):
        self.model = model
        self.model_name = model_name
        self._resolve_model = resolve_model
        self.tools = tools
        self.tool_definitions = tool_definitions
        self._system_prompt = system_prompt
        self._store_factory = store_factory
        self._store: SessionStore | None = None
        self._running = False
        self._steering: deque[dict] = deque()
        self._follow_ups: deque[dict] = deque()
        self.reset()
        if initial_store is not None:
            self._store = initial_store
            self.messages.extend(initial_store.get_messages())
            self._saved_count = len(self.messages)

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

    @property
    def requires_images(self) -> bool:
        return any(
            block["type"] == "image"
            for message in self.messages
            if message["role"] == "user"
            for block in message["content"]
        )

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

        selected = self._resolve_model(name, self.requires_images)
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

        # 系统提示由应用重建。新会话首次有消息时才创建文件。
        self._store = None
        self._saved_count = len(self.messages)

    def _save_pending_messages(self) -> None:
        """从第一条尚未成功写入的消息开始，写入失败时保留进度。"""
        if self._saved_count == len(self.messages):
            return
        if self._store is None:
            if self._store_factory is None:
                return
            self._store = self._store_factory()

        while self._saved_count < len(self.messages):
            message = self.messages[self._saved_count]
            if "error_message" in message:
                # 服务端异常详情只在当前进程显示。
                message = message.copy()
                del message["error_message"]
            self._store.append_message(message)
            self._saved_count += 1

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
            # 如果上一次写入失败，先补齐历史，避免重跑模型和工具。
            self._save_pending_messages()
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
            self._save_pending_messages()
            return self.messages
        finally:
            self._clear_queues()
            self._running = False
