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

    @staticmethod
    def _has_images(messages: list[dict]) -> bool:
        return any(
            block["type"] == "image"
            for message in messages
            if message["role"] == "user"
            for block in message["content"]
        )

    @property
    def requires_images(self) -> bool:
        return self._has_images(self.messages)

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

    def _initial_messages(self) -> list[dict]:
        if not self._system_prompt:
            return []
        return [{
            "role": "system",
            "content": [{"type": "text", "text": self._system_prompt}],
        }]

    @property
    def leaf_id(self) -> str | None:
        """当前已保存的消息节点。"""
        return self._store.leaf_id if self._store is not None else None

    def get_tree(self) -> list[dict]:
        """返回已保存的树副本，不触发新建会话文件。"""
        return self._store.get_tree() if self._store is not None else []

    def branch(self, entry_id: str) -> None:
        """在两轮提问之间切换到指定消息，下一轮从该节点续写。"""
        if self._running:
            raise RuntimeError("请等待当前回复结束后再切换分支")
        if self._store is None:
            raise RuntimeError("当前会话没有已保存的节点")
        if not isinstance(entry_id, str) or not entry_id:
            raise ValueError("分支目标必须是已有的消息节点")

        # 上一轮可能只保存了部分消息，补写后才能判断当前位置。
        self._save_pending_messages()
        if entry_id == self._store.leaf_id:
            return

        messages = self._initial_messages()
        messages.extend(row["message"] for row in self._store.get_branch(entry_id))
        if self._resolve_model is not None and self.model_name is not None and self._has_images(messages):
            self._resolve_model(self.model_name, True)

        # 存储层会校验工具配对。写入成功后再替换内存，防止失败时丢失上下文。
        self._store.branch(entry_id)
        self.messages = messages
        self._saved_count = len(messages)
        self._clear_queues()

    def reset(self) -> None:
        """开始新对话，保留初始系统提示词和当前模型、工具配置。"""
        if self._running:
            raise RuntimeError("请等待当前回复结束后再新建会话")

        self._clear_queues()
        self.messages = self._initial_messages()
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
