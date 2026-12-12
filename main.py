import argparse
import asyncio
import sys
from pathlib import Path

from app import run_prompt
from config import load_settings, load_trust_file, resolve_project_trust
from resources import load_project_context_files, render_project_context, build_initial_prompt


def main(argv=None, *, client_factory=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--model", help="覆盖配置文件中的模型名")
    parser.add_argument("--base-url")
    parser.add_argument("--cwd", type=Path)
    trust = parser.add_mutually_exclusive_group()
    trust.add_argument(
        "--approve", dest="trust_override", action="store_const", const=True,
        help="仅本次允许加载项目配置",
    )
    trust.add_argument(
        "--no-approve", dest="trust_override", action="store_const", const=False,
        help="仅本次跳过项目配置",
    )
    parser.add_argument("attachments", nargs="*", metavar="@FILE")
    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--tools",
        "--enable-tools",
        dest="enabled_tools",
        type=lambda value: [
            name.strip()
            for name in value.split(",")
            if name.strip()
        ],
    )

    group.add_argument(
        "--no-tools",
        dest="enabled_tools",
        action="store_const",
        const=[],
    )
    args = parser.parse_intermixed_args(argv)

    try:


        cwd = (args.cwd or Path.cwd()).resolve()
        file_args = []
        for attachment in args.attachments:
            if not attachment.startswith("@") or attachment == "@":
                parser.error(f"附件应使用 @文件路径，收到 {attachment!r}")

            file_args.append(attachment[1:])
        prompt = build_initial_prompt(
            args.prompt,
            file_args,
            cwd=cwd,
        )
        user_dir = Path.home() / ".water_agent"
        decisions = load_trust_file(user_dir / "trust.json")
        trusted = resolve_project_trust(cwd, decisions, override=args.trust_override)
        cli = {
            "model_name": args.model,
            "base_url": args.base_url,
            "enabled_tools": args.enabled_tools,
        }
        settings = load_settings(cwd, cli, project_trusted=trusted, user_dir=user_dir)
        context_files = load_project_context_files(cwd, user_dir)
        system_prompt = render_project_context(context_files)

    except (ValueError, OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1

    model_name = settings.get("model_name")
    if not model_name or not model_name.strip():
        print("请通过 --model 或 settings.json 中的 model_name 指定模型", file=sys.stderr)
        return 1

    if client_factory is None:
        from openai import AsyncOpenAI

        client_factory = AsyncOpenAI

    try:
        history = asyncio.run(
            run_prompt(
                prompt,
                model_name,
                client_factory=client_factory,
                base_url=settings.get("base_url"),
                cwd=cwd,
                enabled_tools=settings.get("enabled_tools"),
                system_prompt=system_prompt,
            )
        )
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 1

    reply = history[-1]
    if reply.get("stop_reason") in ("error", "aborted"):
        print(reply.get("error_message") or "模型请求失败或中止", file=sys.stderr)
        return 1

    text = "".join(
        block["text"] for block in reply["content"] if block["type"] == "text"
    )
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
