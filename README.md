# Water Agent

Water Agent 是一个 Python 编码助手，提供 Windows 桌面界面、终端交互和 Python SDK。

[下载 Windows x64 免安装版](https://github.com/wjj123a/water-agent/releases/latest/download/WaterAgent-Windows-x64.zip) · [版本说明与 SHA-256 校验文件](https://github.com/wjj123a/water-agent/releases/latest)

## Windows 桌面版

1. 下载并完整解压 `WaterAgent-Windows-x64.zip`。打开解压目录中的 `WaterAgent.exe`，请保留同级的 `_internal` 目录。
2. 打开 **设置 → 提供商 → 添加**，填写自己的 OpenAI 兼容服务地址、API Key 和模型 ID，点击 **保存并使用**。使用内置 Agnes 国内站也可设置环境变量 `AGNES_API_KEY`。
3. 点击输入框下方的目录切换工作区。默认工作区是 `%USERPROFILE%\WaterAgentWorkspace`。

GUI 需要 [Microsoft Edge WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/)，无需另装 Python。运行项目命令或本地 MCP 服务时仍需准备相应环境。请仅打开可信项目，工具可以修改文件和执行命令。模型请求会将对话及相关上下文发送给所选服务。

同一用户的桌面版和命令行版共享 `%USERPROFILE%\.water_agent` 下的配置与会话。Windows 的自定义提供商密钥使用 DPAPI 保护。请勿分享整个用户数据目录。升级时关闭旧版，将新版解压到新目录即可。

## 资源包管理中心（开发版）

点击顶栏的资源包按钮、进入 **设置 → 工作区 → 资源包管理中心**，或在输入框中发送 `/packages`。已发布的 v0.1.0 尚无管理中心，可按[原有工作区方式](packages/ecommerce/README.md)加载本地包。

1. 选择包名预览功能。开发版源码和 Windows 构建提供「电商经营分析」与「Python 学习助手」两个可选示例。
2. 点击「仅使用此包」切换，或用开关组合多个包。确认来源和目录后点「信任并应用」。应用完成后，顶栏和详情显示实际加载的包、工具及命令。带「填入」的命令可以放到空白输入框，由你决定是否发送。
3. 选择「不使用资源包」并应用可停用所有包。「跟随配置」恢复用户、可信项目和启动参数中的包设置。GUI 的选择单独保存在 `~/.water_agent/gui-packages/`，每个工作区独立，不修改原 settings.json 或 CLI 配置。启动时使用 `--no-packages` 优先级最高。
4. 「添加本地包」登记已解压的目录，不复制文件。停用后可将手动添加的目录从列表移除，保留原文件。扩展代码会在本机执行，工具白名单不能隔离 Python 代码。请只启用可信来源的包。停用包不删除历史对话，不影响独立配置的工具、技能或 MCP 连接。

启用[电商经营分析](packages/ecommerce/README.md)后，输入 `/shop 7` 可离线查看模拟经营概览。若希望只开放六个只读查询工具，请使用 `packages/ecommerce/demo` 工作区并信任其项目设置。在普通项目中勾选该包会保留原有工作区工具。

本地包支持 `extensions/`、`skills/`、`prompts/`、`themes/`。可参照 [water-package.json](packages/ecommerce/water-package.json) 在根目录附加名称、简介和功能说明，供启用前预览。清单只提供描述，不执行注册、不授予权限。启用后以实际注册和当前工具权限为准。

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
