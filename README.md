# Water Agent

Water Agent 是一个 Python 编码助手，提供 Windows 桌面界面、终端交互和 Python SDK。

[下载 Windows x64 免安装版](https://github.com/wjj123a/water-agent/releases/latest/download/WaterAgent-Windows-x64.zip) · [版本说明与 SHA-256 校验文件](https://github.com/wjj123a/water-agent/releases/latest)

## Windows 桌面版

1. 下载并完整解压 `WaterAgent-Windows-x64.zip`。打开解压目录中的 `WaterAgent.exe`，请保留同级的 `_internal` 目录。
2. 打开 **设置 → 提供商 → 添加**，填写自己的 OpenAI 兼容服务地址、API Key 和模型 ID，点击 **保存并使用**。使用内置 Agnes 国内站也可设置环境变量 `AGNES_API_KEY`。
3. 点击输入框下方的目录切换工作区。默认工作区是 `%USERPROFILE%\WaterAgentWorkspace`。

GUI 需要 [Microsoft Edge WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/)，无需另装 Python。运行项目命令或本地 MCP 服务时仍需准备相应环境。请仅打开可信项目，工具可以修改文件和执行命令。模型请求会将对话及相关上下文发送给所选服务。

同一用户的桌面版和命令行版共享 `%USERPROFILE%\.water_agent` 下的配置与会话。Windows 的自定义提供商密钥使用 DPAPI 保护。请勿分享整个用户数据目录。升级时关闭旧版，将新版解压到新目录即可。

## 可选资源包

[电商经营分析示例](packages/ecommerce/README.md) 包含模拟店铺、六个只读工具、周报模板和经营诊断技能。切换到 `packages/ecommerce/demo` 工作区，确认代码可信后在 **设置 → 工作区** 中选择 **仅本次信任**，发送 `/shop 7` 即可离线查看经营概览。其他工作区默认不加载此包。

## 从源码运行

安装 Python 3.12+ 和 [uv](https://docs.astral.sh/uv/)，在仓库根目录运行

```powershell
uv sync --locked
uv run python -m water_agent --gui
uv run python -m unittest discover -s tests -v
```

源码中的 `examples/` 和 `tests/` 分别用于示例和回归验证，无需复制到免安装目录。

## 构建 Windows x64 免安装包

在 Windows x64 的 PowerShell 中运行

```powershell
$env:UV_PROJECT_ENVIRONMENT = 'build/windows-env'
uv sync --locked --group bundle --no-install-project --no-dev --python 3.12
build/windows-env/Scripts/python.exe -I -X utf8 scripts/build_windows.py
```

生成的 ZIP 和 `SHA256SUMS.txt` 位于 `dist/v<版本号>/`。下载后可用以下命令计算摘要，与发布页的校验文件比对。

```powershell
Get-FileHash -Algorithm SHA256 .\WaterAgent-Windows-x64.zip
```
