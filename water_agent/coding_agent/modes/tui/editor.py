from collections.abc import Callable, Iterable

from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent

from water_agent.coding_agent.mcp.context import MCP_COMMANDS
from water_agent.coding_agent.resources.prompt_templates import INTERACTIVE_COMMANDS
from water_agent.coding_agent.session.session import AgentSession


class CommandCompleter(Completer):
    def __init__(self, session: AgentSession):
        self.session = session
        self.themes = ["system", "light", "dark"]

    def get_completions(self, document: Document, complete_event: CompleteEvent) -> Iterable[Completion]:
        text = document.text_before_cursor
        if not text.startswith("/") or "\n" in text:
            return
        command, space, prefix = text.partition(" ")
        session = self.session
        if not space:
            names = INTERACTIVE_COMMANDS.union(session.prompt_templates)
            names.update("skill:" + name for name in session.skills)
            if session.mcp:
                names.update(MCP_COMMANDS)
            if session.extensions:
                names.update(session.extensions.commands)
            choices = ["/" + name for name in names]
            prefix = command
        elif command == "/model":
            choices = [item["name"] for item in session.get_available_models()]
        else:
            choices = {
                "/theme": self.themes, "/trust": ["once", "always", "revoke", "off"],
                "/settings": ["theme", "temperature", "top_p", "max_output_tokens"],
                "/tree": ["--summary"],
            }.get(command, [])
        for name in sorted(choices):
            if name.startswith(prefix) and name.isprintable():
                yield Completion(name, start_position=-len(prefix))


def bindings(save_draft: Callable[[str], None], last_answer: Callable[[], str | None]) -> KeyBindings:
    keys = KeyBindings()

    @keys.add("enter", eager=True)
    def accept(event: KeyPressEvent) -> None:
        buffer: Buffer = event.current_buffer
        if buffer.complete_state and buffer.complete_state.current_completion:
            buffer.complete_state = None
        else:
            buffer.validate_and_handle()

    @keys.add("escape", "enter")
    @keys.add("c-j")
    def newline(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    @keys.add("c-c", eager=True)
    def cancel(event: KeyPressEvent) -> None:
        event.app.exit(result="/cancel")

    @keys.add("escape", "y")
    def copy_answer(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text(last_answer() or "")

    def shortcut(key: str, command: str) -> None:
        @keys.add(key)
        def submit(event: KeyPressEvent) -> None:
            save_draft(event.current_buffer.text)
            event.current_buffer.reset()
            event.app.exit(result=command)

    shortcut("f2", "/models")
    shortcut("f3", "/sessions")
    shortcut("f5", "/reload")
    shortcut("f6", "/expand")
    return keys
