"""Windows 免安装程序入口。程序目录与工作区互相独立。"""

import ctypes
import multiprocessing
import os
import sys
from pathlib import Path


def main() -> int:
    from water_agent.coding_agent.main import main as launch

    workspace = Path.home() / "WaterAgentWorkspace"
    workspace.mkdir(parents=True, exist_ok=True)
    return launch(["--gui", "--cwd", str(workspace)])


def start() -> int:
    multiprocessing.freeze_support()
    # 无控制台时第三方库仍可能写日志。不要把配置或异常文本写入分发目录。
    for name, mode in (("stdin", "r"), ("stdout", "w"), ("stderr", "w")):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, mode, encoding="utf-8"))
    try:
        result = main()
        if result == 0:
            return 0
        reason = "请检查用户目录下的 .water_agent 设置。"
    except Exception as exc:
        reason = f"错误类型 {type(exc).__name__}。请完整解压 ZIP，并检查 WebView2 运行时。"
    ctypes.windll.user32.MessageBoxW(None, "Water Agent 启动失败。\n" + reason, "Water Agent", 0x10)
    return 1


if __name__ == "__main__":
    raise SystemExit(start())
