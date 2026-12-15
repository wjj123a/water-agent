Water Agent {version} · Windows x64

请先完整解压 ZIP，再打开 WaterAgent.exe。请保留同目录的 _internal 文件夹。
运行图形界面无需另装 Python。需要 Microsoft Edge WebView2 Runtime。
https://developer.microsoft.com/microsoft-edge/webview2/

首次进入后，从“设置 → 提供商”添加自己的服务、Base URL、API Key 和模型 ID。
选择“保存并使用”切换到第一个模型。请核对服务地址，模型请求会发送当前对话上下文。
程序不提供内置密钥。使用内置 Agnes 时也可在系统中设置 AGNES_API_KEY。

点击窗口顶栏的资源包按钮，或输入 /packages。可查看功能、切换、组合或停用资源包。
自带电商经营分析和 Python 学习助手两个可选示例。电商包内置模拟数据，启用后可输入 /shop 7。
添加其他本地包时请先解压，再选择包根目录。启用 Python 扩展会在本机执行代码，请仅启用可信来源。
资源包选择仅对当前工作区生效。切换资源包不会关闭宿主原有的文件与命令工具。

默认工作区为 %USERPROFILE%\WaterAgentWorkspace。点击输入框下方目录可以选择项目。
工具能读取和修改文件、执行命令。请只打开可信项目，运行前备份重要文件。
设置、提供商和会话保存在 %USERPROFILE%\.water_agent，与同一用户的命令行版共享。
Windows 自定义提供商密钥由当前用户的 DPAPI 保护。会话内容仍保存在本地，请勿共享数据目录。
升级时解压到新文件夹，退出旧程序后启动新版即可。删除程序文件夹不会清除用户数据。
具体项目、外部工具或 MCP 服务仍可能需要另外安装运行环境。

https://github.com/wjj123a/water-agent/releases
