"""命令行参数定义。"""

import argparse
from pathlib import Path

from water_agent.ai.client import AGNES_TEST_MODEL

from .config.storage import save_json
from .config.trust import load_trust_file, resolve_project_trust, trust_data
from .modes.presentation import clean


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m water_agent")
    parser.add_argument("prompt", nargs="?", help="单次提问的提示词")
    parser.add_argument(
        "--print", "-p", dest="print_mode", action="store_true",
        help="运行一条任务，打印回答后退出。未提供提示词时可从标准输入读取。",
    )
    parser.add_argument("--gui", action="store_true", help="打开桌面窗口，支持 --agnes、--cwd 和 --continue")
    parser.add_argument("--no-tui", action="store_true", help="交互时使用普通行编辑器，关闭富文本界面")
    parser.add_argument("--mode", choices=("text", "json", "rpc"), help="默认 text，json 输出事件，rpc 持续收发 JSONL 命令和事件")
    parser.add_argument(
        "--interactive", action="store_true",
        help="连续对话，忙碌时输入文字引导，/follow 追加任务，/cancel 取消，"
             "/model 查看或切换模型，/tree 查看并切换分支，/fork 复制所选节点之前的历史，"
             "/tree --summary [重点] 在切换时概括离开分支的工作，"
             "/thinking [等级] [预算] 设置推理，/usage 查看用量和费用，"
             "/compact [--keep N] [摘要重点] 手动压缩，默认保留约 20000 个 token，"
             "/skills 查看技能，/skill:名称 [请求] 加载技能，/prompts 查看提示词模板，"
             "/packages 查看资源包，/theme [名称] 查看或切换主题，"
             "/new 重置，/exit 退出",
    )
    parser.add_argument(
        "--stream", action=argparse.BooleanOptionalAction,
        help="实时显示回复，交互、JSON 和 RPC 模式默认开启，单次文本提问默认关闭",
    )
    parser.add_argument("--model", help="指定本次模型，优先于会话记录和配置文件")
    parser.add_argument("--temperature", type=float, help="采样温度")
    parser.add_argument("--top-p", type=float, help="核采样概率")
    parser.add_argument("--max-output-tokens", type=int, help="本次请求的最大输出 token 数")
    parser.add_argument("--thinking", help="模型声明支持的推理等级")
    parser.add_argument("--thinking-budget", type=int, help="推理 token 预算")
    parser.add_argument("--max-retries", type=int, help="最大重试次数，0 表示关闭")
    parser.add_argument("--retry-delay-ms", type=int, help="首次退避等待毫秒数")
    parser.add_argument("--max-retry-delay-ms", type=int, help="单次退避最长毫秒数")
    parser.add_argument(
        "--context-window", type=int, metavar="N",
        help="上下文窗口大小（token），超预算时尝试压缩已保存的历史，仍超预算则停止发送",
    )
    parser.add_argument("--no-auto-compact", action="store_true", help="关闭自动压缩，保留请求前预算检查")
    parser.add_argument(
        "--keep-recent-tokens", type=int, metavar="N",
        help="自动压缩时近期原文的保留目标，默认可用预算的四分之一，最多 20000 个 token",
    )
    parser.add_argument(
        "--reserve-tokens", type=int, metavar="N",
        help="从窗口中预留的 token 数，默认 0，需配合 --context-window 使用",
    )
    parser.add_argument(
        "--model-input",
        choices=("text", "text,image"),
        metavar="INPUT",
        help="覆盖本次模型的输入能力，可选 text 或 text,image，默认按 model_inputs 或 models 配置",
    )
    service = parser.add_mutually_exclusive_group()
    service.add_argument("--base-url")
    service.add_argument(
        "--agnes", action="store_true",
        help=f"使用 Agnes 国内站和 AGNES_API_KEY，默认模型 {AGNES_TEST_MODEL}",
    )
    parser.add_argument("--cwd", type=Path)
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument(
        "--resume", "-r", action="store_true",
        help="按编号选择当前工作区的会话，无提问时进入交互模式",
    )
    recovery.add_argument(
        "--continue", "-c", dest="continue_recent", action="store_true",
        help="恢复当前工作区最近修改的会话，没有历史时开始新会话",
    )
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument(
        "--session-dir", type=Path, metavar="DIR",
        help="会话保存目录，相对路径基于工作区。默认在 ~/.water_agent/sessions 下按工作区保存",
    )
    storage.add_argument(
        "--no-session", action="store_true",
        help="本次不保存会话。默认明文保存对话、附件内容和工具结果",
    )
    parser.add_argument(
        "--system-prompt", metavar="TEXT_OR_FILE", help="用文本或文件覆盖 SYSTEM.md",
    )
    parser.add_argument(
        "--append-system-prompt", action="append", metavar="TEXT_OR_FILE",
        help="用文本或文件覆盖 APPEND_SYSTEM.md，可重复指定，按顺序追加",
    )
    parser.add_argument(
        "--no-context-files", "-nc", action="store_true",
        help="跳过 AGENTS.md、CLAUDE.md 等目录说明，保留基础和追加提示词",
    )
    parser.add_argument("--no-skills", action="store_true", help="本次不发现用户和项目技能")
    package_flags = parser.add_mutually_exclusive_group()
    package_flags.add_argument("--package", action="append", metavar="DIR",
                               help="本次加载可信本地资源包及其 Python 扩展，相对工作区，可重复")
    package_flags.add_argument("--no-packages", action="store_true", help="本次跳过所有配置的资源包")
    parser.add_argument("--use-theme", "--theme", dest="theme", metavar="NAME", help="本次交互使用指定的终端主题")
    parser.add_argument(
        "-e", "--extension", action="append", type=Path, metavar="FILE.py",
        help="在进程内运行指定的可信 Python 扩展，可重复指定，路径相对工作区",
    )
    parser.add_argument(
        "--mcp-config", type=Path, metavar="FILE",
        help="加载可信的 MCP JSON 配置，连接 stdio 或 Streamable HTTP 服务，路径相对工作区",
    )
    templates = parser.add_mutually_exclusive_group()
    templates.add_argument("--prompt-template", action="append", type=Path, metavar="PATH",
                           help="额外加载指定的 Markdown 模板文件或目录，可重复使用")
    templates.add_argument("--no-prompt-templates", "-np", action="store_true", help="本次禁用提示词模板")
    trust = parser.add_mutually_exclusive_group()
    trust.add_argument(
        "--approve", dest="trust_override", action="store_const", const=True,
        help="仅本次信任项目，加载项目配置、提示词、技能、主题及配置包中的 Python 扩展",
    )
    trust.add_argument(
        "--no-approve", dest="trust_override", action="store_const", const=False,
        help="仅本次跳过项目配置、系统提示词、技能、模板、主题和资源包的自动加载",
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
    return parser


def choose_trust(cwd: Path, user_dir: Path, override: bool | None, interactive: bool) -> bool:
    path = user_dir / "trust.json"
    decisions = load_trust_file(path)
    known = {Path(key) for key, value in decisions.items() if value is not None}
    if override is not None or not interactive or known.intersection((cwd, *cwd.parents)):
        return resolve_project_trust(cwd, decisions, override=override)
    try:
        choice = input(f"信任 {clean(str(cwd))} 并加载项目设置、资源包和扩展代码？"
                       " [1] 仅本次  [2] 始终信任  [回车] 跳过 > ").strip()
    except (EOFError, KeyboardInterrupt):
        return False
    if choice == "2":
        save_json(path, trust_data(path, cwd, True))
    return choice in ("1", "2")
