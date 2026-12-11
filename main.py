import argparse
import asyncio
import sys
from pathlib import Path

from app import run_prompt


def main(argv=None, *, client_factory=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url")
    parser.add_argument("--cwd")
    args = parser.parse_args(argv)

    if client_factory is None:
        from openai import AsyncOpenAI

        client_factory = AsyncOpenAI

    try:
        history = asyncio.run(
            run_prompt(
                args.prompt,
                args.model,
                client_factory=client_factory,
                base_url=args.base_url,
                cwd=Path.cwd() if args.cwd is None else args.cwd,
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