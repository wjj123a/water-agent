"""会话浏览和选择逻辑同时供普通交互与富文本界面使用。"""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from water_agent.coding_agent.modes.tui import TerminalUI
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore

HELP = """会话  /sessions [关键词]   /name 名称   /tags 标签…   /tags - 清空   /stats
分支  /tree [--summary]   /fork   /new   /compact
模型  /models   /model 名称   /usage   /thinking
配置  /trust   /settings   /theme   /reload   /packages   /skills   /prompts
输入  /follow 消息   /steer 消息   /cancel   /exit
TUI  Alt+Enter 或 Ctrl+J 换行，↑↓ 历史，Alt+Y 插入上次回复，Ctrl+C 取消
     F2 模型，F3 会话，F5 重载，F6 展开，/copy [编号] 复制到输入框"""


def find_sessions(directory: Path, cwd: Path, query: str) -> list[tuple[Path, str]]:
    rows = []
    for item in SessionStore.list_sessions(directory, cwd=cwd):
        try:
            store = SessionStore.open_selected(item, cwd=cwd)
        except (OSError, ValueError):
            continue
        stamp = item.modified.astimezone().strftime("%m-%d %H:%M")
        tags = " ".join(f"#{tag}" for tag in store.tags)
        label = f"{stamp}  {item.session_id[:8]}  {store.name or '未命名'}  {tags}  {item.preview}"
        if query.casefold() in label.casefold():
            rows.append((item.path, label))
    return rows


async def select(labels: list[str], read: Callable[[str], Awaitable[str]],
                 notify: Callable[[str], None]) -> int | None:
    if not labels:
        notify("没有匹配的选项。")
        return None
    for number, label in enumerate(labels, 1):
        notify(f"{number:>3}. {label}")
    while True:
        choice = (await read("编号（回车或 q 取消）> ")).strip()
        if choice.lower() in ("", "q", "/cancel", "/exit"):
            notify("已取消选择。")
            return None
        if choice.isdecimal() and len(choice) <= len(str(len(labels))) and 1 <= int(choice) <= len(labels):
            return int(choice) - 1
        notify(f"请输入 1 到 {len(labels)} 之间的编号。")


async def browse(command: str, session: AgentSession, directory: Path | None, ui: TerminalUI | None,
                 read: Callable[[str], Awaitable[str]], notify: Callable[[str], None]) -> None:
    action, _, value = command.partition(" ")
    value = value.strip()
    if action == "/help":
        notify(HELP)
    elif action == "/name":
        if value:
            session.set_session_name(value)
        notify(f"名称：{session.session_name or '未命名'}")
    elif action == "/tags":
        if value:
            session.set_session_tags([] if value == "-" else value.split())
        notify("标签：" + (" ".join(session.session_tags) or "无"))
    elif action == "/stats":
        stats = session.get_session_stats()
        notify(f"{session.session_name or '未命名'}  {' '.join(session.session_tags)}  {session.session_id}\n"
               f"模型 {session.model_name}  用户 {stats['user_messages']}  助手 {stats['assistant_messages']}  "
               f"工具调用 {stats['tool_calls']}  结果 {stats['tool_results']}\n{session.usage_stats.format()}")
    elif action == "/sessions":
        if directory is None:
            raise ValueError("当前未启用会话持久化。")
        rows = await asyncio.to_thread(find_sessions, directory, session.cwd, value)
        index = await select([label for _, label in rows], read, notify)
        if index is not None:
            await session.switch_session(rows[index][0])
            notify(f"已切换到 {session.session_name or session.session_id}，模型 {session.model_name}")
            if ui:
                ui.last_batch.clear()
                if last := session.get_last_assistant_text():
                    ui.renderer.answer(last)
    elif action == "/models":
        names = [m["name"] for m in session.get_available_models()]
        index = await select([("● " if n == session.model_name else "  ") + n for n in names], read, notify)
        if index is not None:
            await session.switch_model(names[index])
            notify(f"已切换模型：{session.model_name}")
    elif action == "/expand":
        if not ui:
            raise ValueError("请在 TUI 中展开工具结果。")
        ui.expand()
    elif action == "/copy":
        if not ui:
            raise ValueError("请在 TUI 中复制到输入框。")
        answers = ["".join(b["text"] for b in m["content"] if b["type"] == "text")
                   for m in session.messages if m["role"] == "assistant"]
        answers = [text for text in reversed(answers) if text.strip()]
        if value == "list":
            for n, text in enumerate(answers, 1):
                notify(f"{n}. {text[:60]}")
            return
        if not value:
            value = "1"
        if not value.isdecimal() or len(value) > len(str(len(answers))) or not 1 <= int(value) <= len(answers):
            raise ValueError("没有对应的历史回复，/copy list 查看编号。")
        ui.set_draft(answers[int(value) - 1])
