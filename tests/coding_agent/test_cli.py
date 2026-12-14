import io
import json
import os
import sys
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent.coding_agent.core.app import run_prompt
from water_agent.coding_agent.main import main


def make_client_factory(create):
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        close=AsyncMock(),
    )
    return Mock(return_value=client)


def setUpModule():
    home = Path(unittest.enterModuleContext(TemporaryDirectory()))
    unittest.enterModuleContext(patch.object(Path, "home", return_value=home))


def tool_response(name, call_id, arguments):
    tool_call = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )
    choice = SimpleNamespace(
        message=SimpleNamespace(content=None, tool_calls=[tool_call]),
        finish_reason="tool_calls",
    )
    return SimpleNamespace(choices=[choice])


def text_response(text):
    choice = SimpleNamespace(
        message=SimpleNamespace(content=text, tool_calls=None),
        finish_reason="stop",
    )
    return SimpleNamespace(choices=[choice])


def run_cli_prompt(workspace, prompt, *responses, cwd=None, options=()):
    create = AsyncMock(side_effect=responses)
    stdout = io.StringIO()
    stderr = io.StringIO()
    argv = [prompt, "--model", "test-model", *options]
    if cwd is not None:
        argv.extend(["--cwd", str(cwd)])
    env = {key: os.environ[key] for key in ("SystemRoot", "PATH") if key in os.environ}
    env["OPENAI_API_KEY"] = "fake-key"
    with chdir(workspace), patch.dict(os.environ, env, clear=True):
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(argv, client_factory=make_client_factory(create))
    requests = [call.kwargs for call in create.await_args_list]
    return status, stdout.getvalue(), stderr.getvalue(), requests


class CliToolSelectionTests(unittest.TestCase):
    def test_default_keeps_all_workspace_tools(self):
        with TemporaryDirectory() as directory:
            status, _, _, requests = run_cli_prompt(directory, "你好", text_response("你好"))

        self.assertEqual(status, 0)
        self.assertCountEqual(
            [tool["function"]["name"] for tool in requests[0]["tools"]],
            ["read", "ls", "find", "grep", "write", "edit", "powershell", "bash"],
        )

    def test_tools_allows_read_but_blocks_unlisted_write(self):
        with TemporaryDirectory() as directory:
            note = Path(directory) / "note.txt"
            note.write_text("原文", encoding="utf-8")
            status, stdout, stderr, requests = run_cli_prompt(
                directory, "读取 note.txt",
                tool_response("read", "call-read", {"path": "note.txt"}),
                tool_response("write", "call-write", {"path": "note.txt", "content": "改写"}),
                text_response("读到了原文。"),
                options=("--tools", "read,ls,grep"),
            )
            self.assertEqual(note.read_text(encoding="utf-8"), "原文")

        self.assertEqual((status, stdout, stderr), (0, "读到了原文。\n", ""))
        for request in requests:
            names = [tool["function"]["name"] for tool in request["tools"]]
            self.assertCountEqual(names, ["read", "ls", "grep"])
        self.assertEqual(requests[1]["messages"][-1], {
            "role": "tool", "tool_call_id": "call-read", "content": "原文",
        })
        self.assertEqual(requests[2]["messages"][-1], {
            "role": "tool", "tool_call_id": "call-write", "content": "工具write未注册",
        })

    def test_cli_passes_a_list_of_complete_names_to_run_prompt(self):
        with TemporaryDirectory() as directory, patch("water_agent.coding_agent.main.run_prompt", wraps=run_prompt) as run:
            run_cli_prompt(
                directory, "读取文件", text_response("完成"), options=("--tools", "read, ls,grep"),
            )
        self.assertEqual(run.await_args.kwargs["enabled_tools"], ["read", "ls", "grep"])

    def test_no_tools_omits_definitions_and_blocks_execution(self):
        with TemporaryDirectory() as directory:
            status, stdout, stderr, requests = run_cli_prompt(
                directory, "你好",
                tool_response("write", "call-write", {"path": "note.txt", "content": "新内容"}),
                text_response("未写入。"),
                options=("--no-tools",),
            )
            self.assertFalse((Path(directory) / "note.txt").exists())

        self.assertEqual((status, stdout, stderr), (0, "未写入。\n", ""))
        for request in requests:
            self.assertNotIn("tools", request)
        self.assertEqual(requests[1]["messages"][-1], {
            "role": "tool", "tool_call_id": "call-write", "content": "工具write未注册",
        })


class CliTests(unittest.TestCase):
    def test_prints_final_assistant_text(self):
        create = AsyncMock(return_value=text_response("Hello!"))
        factory = make_client_factory(create)
        stdout = io.StringIO()
        stderr = io.StringIO()

        with chdir(Path.home()), patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}, clear=True):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = main(
                    ["Say hello.", "--model", "test-model", "--base-url", "https://example.invalid/v1"],
                    client_factory=factory,
                )

        self.assertEqual(status, 0)
        self.assertEqual(stdout.getvalue(), "Hello!\n")
        self.assertEqual(stderr.getvalue(), "")
        factory.assert_called_once_with(api_key="fake-key", base_url="https://example.invalid/v1")
        create.assert_awaited_once()
        request = create.await_args.kwargs
        self.assertEqual(request["model"], "test-model")
        self.assertEqual(request["messages"], [{"role": "user", "content": "Say hello."}])

    def test_prints_model_error_to_stderr_and_returns_failure(self):
        create = AsyncMock(side_effect=ConnectionError("connection refused"))
        factory = make_client_factory(create)
        stdout = io.StringIO()
        stderr = io.StringIO()

        with chdir(Path.home()), patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}, clear=True):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = main(["Say hello.", "--model", "test-model", "--max-retries", "0"], client_factory=factory)

        self.assertEqual(status, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("connection refused", stderr.getvalue())
        create.assert_awaited_once()

    def test_reads_utf8_file_from_cli_working_directory(self):
        file_text = "你好，Water Agent\n"
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "docs").mkdir()
            (workspace / "docs" / "note.txt").write_text(file_text, encoding="utf-8")
            status, stdout, stderr, requests = run_cli_prompt(
                workspace, "读取 docs/note.txt",
                tool_response("read", "call-read", {"path": "docs/note.txt"}),
                text_response("读到了。"),
            )

        self.assertEqual((status, stdout, stderr), (0, "读到了。\n", ""))
        self.assertEqual(len(requests), 2)
        first, second = requests
        self.assertIn("tools", first)
        read_tools = [tool for tool in first["tools"] if tool["function"]["name"] == "read"]
        self.assertEqual(len(read_tools), 1)
        self.assertEqual(read_tools[0]["type"], "function")
        definition = read_tools[0]["function"]
        self.assertTrue(definition["description"])
        self.assertEqual(definition["parameters"]["type"], "object")
        self.assertEqual(definition["parameters"]["required"], ["path"])
        self.assertEqual(definition["parameters"]["properties"]["path"]["type"], "string")
        self.assertEqual(second["tools"], first["tools"])

        user, assistant, tool_result = second["messages"]
        self.assertEqual(user, {"role": "user", "content": "读取 docs/note.txt"})
        self.assertEqual(assistant["role"], "assistant")
        call, = assistant["tool_calls"]
        self.assertEqual(call["id"], "call-read")
        self.assertEqual(call["function"]["name"], "read")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "docs/note.txt"})
        self.assertEqual(tool_result, {"role": "tool", "tool_call_id": "call-read", "content": file_text})

    def test_sends_read_error_for_missing_file_from_cli(self):
        with TemporaryDirectory() as directory:
            status, stdout, stderr, requests = run_cli_prompt(
                Path(directory), "读取 missing.txt",
                tool_response("read", "call-read", {"path": "missing.txt"}),
                text_response("文件不存在。"),
            )

        self.assertEqual((status, stdout, stderr), (0, "文件不存在。\n", ""))
        self.assertEqual(len(requests), 2)
        result = requests[1]["messages"][-1]
        self.assertEqual(result["role"], "tool")
        self.assertEqual(result["tool_call_id"], "call-read")
        self.assertIn("missing.txt", result["content"])

    def test_lists_then_reads_file_in_one_cli_prompt(self):
        prompt = "列出 docs，读取其中的 note.txt"
        file_text = "你好，Water Agent\n"
        final_text = "note.txt 的内容是：你好，Water Agent"
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "docs").mkdir()
            (workspace / "docs" / "note.txt").write_text(file_text, encoding="utf-8")
            status, stdout, stderr, requests = run_cli_prompt(
                workspace, prompt,
                tool_response("ls", "call-ls", {"path": "docs"}),
                tool_response("read", "call-read", {"path": "docs/note.txt"}),
                text_response(final_text),
            )

        self.assertEqual((status, stdout, stderr), (0, final_text + "\n", ""))
        self.assertEqual(len(requests), 3)
        first, second, third = requests
        self.assertEqual(first["messages"], [{"role": "user", "content": prompt}])
        self.assertTrue(all(tool["type"] == "function" for tool in first["tools"]))
        definitions = {tool["function"]["name"]: tool["function"] for tool in first["tools"]}
        self.assertIn("ls", definitions)
        self.assertIn("read", definitions)
        self.assertTrue(definitions["ls"]["description"])
        ls_parameters = definitions["ls"]["parameters"]
        self.assertEqual(ls_parameters["type"], "object")
        self.assertEqual(ls_parameters["properties"]["path"]["type"], "string")
        self.assertNotIn("path", ls_parameters.get("required", []))
        self.assertEqual(second["tools"], first["tools"])
        self.assertEqual(third["tools"], first["tools"])

        self.assertEqual(second["messages"][:1], first["messages"])
        self.assertEqual(second["messages"][-2]["tool_calls"][0]["id"], "call-ls")
        self.assertEqual(second["messages"][-1], {
            "role": "tool", "tool_call_id": "call-ls", "content": "note.txt",
        })
        self.assertEqual(third["messages"][:3], second["messages"])
        self.assertEqual(third["messages"][-2]["tool_calls"][0]["id"], "call-read")
        self.assertEqual(third["messages"][-1], {
            "role": "tool", "tool_call_id": "call-read", "content": file_text,
        })

    def test_finds_then_reads_nested_file_in_one_cli_prompt(self):
        prompt = "在 docs 中查找 setup.md 并读取。"
        file_text = "安装步骤\n"
        final_text = "已找到并读取 setup.md。"
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            guides = workspace / "docs" / "guides"
            guides.mkdir(parents=True)
            (guides / "setup.md").write_text(file_text, encoding="utf-8")
            status, stdout, stderr, requests = run_cli_prompt(
                workspace, prompt,
                tool_response("find", "call-find", {"pattern": "setup.md", "path": "docs"}),
                tool_response("read", "call-read", {"path": "docs/guides/setup.md"}),
                text_response(final_text),
            )

        self.assertEqual((status, stdout, stderr), (0, final_text + "\n", ""))
        self.assertEqual(len(requests), 3)
        first, second, third = requests
        definitions = {tool["function"]["name"]: tool for tool in first["tools"]}
        self.assertTrue({"find", "ls", "read"}.issubset(definitions))
        find_tool = definitions["find"]
        self.assertEqual(find_tool["type"], "function")
        self.assertTrue(find_tool["function"]["description"])
        parameters = find_tool["function"]["parameters"]
        self.assertEqual(parameters["type"], "object")
        self.assertEqual(parameters["required"], ["pattern"])
        self.assertEqual(parameters["properties"]["pattern"]["type"], "string")
        self.assertEqual(parameters["properties"]["path"]["type"], "string")

        self.assertEqual(second["messages"][-1], {
            "role": "tool", "tool_call_id": "call-find", "content": "guides/setup.md",
        })
        self.assertEqual(third["messages"][:3], second["messages"])
        self.assertEqual(third["messages"][-1], {
            "role": "tool", "tool_call_id": "call-read", "content": file_text,
        })

    def test_reports_no_find_matches_to_cli_model_with_default_path(self):
        final_text = "没有找到 PDF 文件。"
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "note.txt").touch()
            status, stdout, stderr, requests = run_cli_prompt(
                workspace, "查找 PDF 文件。",
                tool_response("find", "call-find", {"pattern": "*.pdf"}),
                text_response(final_text),
            )

        self.assertEqual((status, stdout, stderr), (0, final_text + "\n", ""))
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[1]["messages"][-1], {
            "role": "tool", "tool_call_id": "call-find", "content": "No files found matching pattern",
        })

    def test_searches_contents_then_reads_matching_file_in_one_cli_prompt(self):
        prompt = "搜索 docs 中的 TODO 并读取匹配文件。"
        file_text = "配置指南\nTODO12 补充启动步骤\n"
        final_text = "已找到并读取含 TODO 的文件。"
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            guides = workspace / "docs" / "guides"
            guides.mkdir(parents=True)
            (guides / "setup.md").write_text(file_text, encoding="utf-8")
            status, stdout, stderr, requests = run_cli_prompt(
                workspace, prompt,
                tool_response("grep", "call-grep", {"pattern": "TODO[0-9]+", "path": "docs"}),
                tool_response("read", "call-read", {"path": "docs/guides/setup.md"}),
                text_response(final_text),
            )

        self.assertEqual((status, stdout, stderr), (0, final_text + "\n", ""))
        self.assertEqual(len(requests), 3)
        first, second, third = requests
        definitions = {tool["function"]["name"]: tool for tool in first["tools"]}
        self.assertTrue({"grep", "find", "ls", "read"}.issubset(definitions))
        grep_tool = definitions["grep"]
        self.assertEqual(grep_tool["type"], "function")
        self.assertTrue(grep_tool["function"]["description"])
        parameters = grep_tool["function"]["parameters"]
        self.assertEqual(parameters["type"], "object")
        self.assertEqual(parameters["required"], ["pattern"])
        self.assertEqual(parameters["properties"]["pattern"]["type"], "string")
        self.assertEqual(parameters["properties"]["path"]["type"], "string")
        self.assertEqual(second["tools"], first["tools"])
        self.assertEqual(third["tools"], first["tools"])

        self.assertEqual(second["messages"][-1], {
            "role": "tool", "tool_call_id": "call-grep", "content": "guides/setup.md:2: TODO12 补充启动步骤",
        })
        self.assertEqual(third["messages"][:3], second["messages"])
        self.assertEqual(third["messages"][-1], {
            "role": "tool", "tool_call_id": "call-read", "content": file_text,
        })

    def test_sends_invalid_grep_pattern_error_to_cli_model(self):
        final_text = "正则表达式有误。"
        with TemporaryDirectory() as directory:
            status, stdout, stderr, requests = run_cli_prompt(
                Path(directory), "按模式 [ 搜索。",
                tool_response("grep", "call-grep", {"pattern": "["}),
                text_response(final_text),
            )

        self.assertEqual((status, stdout, stderr), (0, final_text + "\n", ""))
        self.assertEqual(len(requests), 2)
        result = requests[1]["messages"][-1]
        self.assertEqual(result["role"], "tool")
        self.assertEqual(result["tool_call_id"], "call-grep")
        self.assertIn("unterminated character set", result["content"])

    def test_writes_then_reads_utf8_file_in_one_cli_prompt(self):
        prompt = "创建 notes/hello.txt 并读回内容。"
        path = "notes/hello.txt"
        file_text = "你好\n"
        final_text = "写入成功，读回的内容是你好。"
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            status, stdout, stderr, requests = run_cli_prompt(
                workspace, prompt,
                tool_response("write", "call-write", {"path": path, "content": file_text}),
                tool_response("read", "call-read", {"path": path}),
                text_response(final_text),
            )
            self.assertEqual((status, stdout, stderr), (0, final_text + "\n", ""))
            self.assertEqual(len(requests), 3)
            first, second, third = requests
            definitions = {tool["function"]["name"]: tool for tool in first["tools"]}
            self.assertTrue({"write", "read", "ls", "find", "grep"}.issubset(definitions))
            self.assertEqual((workspace / path).read_bytes(), file_text.encode("utf-8"))

        write_tool = definitions["write"]
        self.assertEqual(write_tool["type"], "function")
        self.assertTrue(write_tool["function"]["description"])
        parameters = write_tool["function"]["parameters"]
        self.assertEqual(parameters["type"], "object")
        self.assertCountEqual(parameters["required"], ["path", "content"])
        self.assertEqual(parameters["properties"]["path"]["type"], "string")
        self.assertEqual(parameters["properties"]["content"]["type"], "string")
        self.assertEqual(second["tools"], first["tools"])
        self.assertEqual(third["tools"], first["tools"])

        self.assertEqual(second["messages"][-1], {
            "role": "tool", "tool_call_id": "call-write", "content": f"Successfully wrote to {path}",
        })
        self.assertEqual(third["messages"][:3], second["messages"])
        self.assertEqual(third["messages"][-1], {
            "role": "tool", "tool_call_id": "call-read", "content": file_text,
        })

    def test_reports_write_error_when_cli_targets_a_directory(self):
        final_text = "目标路径是目录，写入失败。"
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            notes = workspace / "notes"
            notes.mkdir()
            keep_file = notes / "keep.txt"
            keep_file.write_bytes(b"keep this file")

            status, stdout, stderr, requests = run_cli_prompt(
                workspace, "把文本写入 notes。",
                tool_response("write", "call-write", {"path": "notes", "content": "新内容"}),
                text_response(final_text),
            )

            self.assertEqual(keep_file.read_bytes(), b"keep this file")

        self.assertEqual((status, stdout, stderr), (0, final_text + "\n", ""))
        self.assertEqual(len(requests), 2)
        result = requests[1]["messages"][-1]
        self.assertEqual(result["role"], "tool")
        self.assertEqual(result["tool_call_id"], "call-write")
        self.assertIn("notes", result["content"])

    def test_edits_then_reads_file_in_one_cli_prompt(self):
        path = "notes/hello.txt"
        prompt = "把 notes/hello.txt 的状态改为完成，再读回内容。"
        original = "状态：草稿\r\n说明：保留\r\n"
        updated = "状态：完成\r\n说明：保留\r\n"
        edits = [{"oldText": "状态：草稿", "newText": "状态：完成"}]
        final_text = "文件已更新。"
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            target = workspace / path
            target.parent.mkdir()
            target.write_bytes(original.encode("utf-8"))

            status, stdout, stderr, requests = run_cli_prompt(
                workspace, prompt,
                tool_response("edit", "call-edit", {"path": path, "edits": edits}),
                tool_response("read", "call-read", {"path": path}),
                text_response(final_text),
            )

            self.assertEqual(target.read_bytes(), updated.encode("utf-8"))

        self.assertEqual((status, stdout, stderr), (0, final_text + "\n", ""))
        self.assertEqual(len(requests), 3)
        first, second, third = requests
        definitions = {tool["function"]["name"]: tool for tool in first["tools"]}
        self.assertIn("edit", definitions)
        definition = definitions["edit"]
        self.assertEqual(definition["type"], "function")
        parameters = definition["function"]["parameters"]
        self.assertCountEqual(parameters["required"], ["path", "edits"])
        self.assertEqual(parameters["properties"]["path"]["type"], "string")
        edits_schema = parameters["properties"]["edits"]
        self.assertEqual(edits_schema["type"], "array")
        self.assertEqual(edits_schema["minItems"], 1)
        self.assertCountEqual(edits_schema["items"]["required"], ["oldText", "newText"])
        self.assertEqual(second["tools"], first["tools"])
        self.assertEqual(third["tools"], first["tools"])

        self.assertEqual(second["messages"][-1], {
            "role": "tool", "tool_call_id": "call-edit", "content": f"Successfully replaced 1 block(s) in {path}.",
        })
        self.assertEqual(third["messages"][:3], second["messages"])
        self.assertEqual(third["messages"][-1], {
            "role": "tool", "tool_call_id": "call-read", "content": updated.replace("\r\n", "\n"),
        })


@unittest.skipUnless(sys.platform == "win32" and which("powershell.exe"), "Requires Windows PowerShell")
class PowerShellCliTests(unittest.TestCase):
    def test_runs_powershell_in_explicit_cli_working_directory(self):
        arguments = {"command": "Get-Content -LiteralPath 'note.txt' -Encoding UTF8", "timeout": 10}
        with TemporaryDirectory() as directory:
            project = Path(directory) / "project space"
            project.mkdir()
            (project / "note.txt").write_text("你好\n", encoding="utf-8")
            status, stdout, stderr, requests = run_cli_prompt(
                directory, "用 PowerShell 读取 note.txt。",
                tool_response("powershell", "call-powershell", arguments),
                text_response("读到了你好。"),
                cwd=project,
            )

        self.assertEqual((status, stdout, stderr), (0, "读到了你好。\n", ""))
        first, second = requests
        tools = [tool for tool in first["tools"] if tool["function"]["name"] == "powershell"]
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["type"], "function")
        parameters = tools[0]["function"]["parameters"]
        self.assertEqual(parameters["required"], ["command"])
        self.assertEqual(parameters["properties"]["command"]["type"], "string")
        self.assertEqual(parameters["properties"]["timeout"]["type"], "number")
        self.assertEqual(second["tools"], first["tools"])
        call, = second["messages"][-2]["tool_calls"]
        self.assertEqual(call["id"], "call-powershell")
        self.assertEqual(json.loads(call["function"]["arguments"]), arguments)
        self.assertEqual(second["messages"][-1], {
            "role": "tool", "tool_call_id": "call-powershell", "content": "Exit code: 0\nstdout:\n你好\nstderr:\n",
        })

    def test_reports_powershell_failure_to_cli_model(self):
        command = "[Console]::Error.WriteLine('diagnostic'); exit 7"
        with TemporaryDirectory() as directory:
            status, stdout, stderr, requests = run_cli_prompt(
                directory, "运行 PowerShell 并解释错误。",
                tool_response("powershell", "call-failed", {"command": command}),
                text_response("命令退出码为 7。"),
            )

        self.assertEqual((status, stdout, stderr), (0, "命令退出码为 7。\n", ""))
        result = requests[1]["messages"][-1]
        self.assertEqual(result["role"], "tool")
        self.assertEqual(result["tool_call_id"], "call-failed")
        self.assertIn("Exit code: 7\nstdout:\n\nstderr:\ndiagnostic", result["content"])


class CliToolValidationTests(unittest.TestCase):
    def test_model_can_correct_invalid_write_after_validation_error(self):
        with TemporaryDirectory() as directory:
            status, stdout, stderr, requests = run_cli_prompt(
                directory, "写入 note.txt",
                tool_response("write", "call-bad", {"path": "note.txt", "content": 42}),
                tool_response("write", "call-good", {"path": "note.txt", "content": "你好"}),
                text_response("写入成功。"),
                options=("--tools", "write"),
            )
            self.assertEqual((Path(directory) / "note.txt").read_text(encoding="utf-8"), "你好")

        self.assertEqual((status, stdout, stderr), (0, "写入成功。\n", ""))
        first, second, third = requests
        self.assertEqual([tool["function"]["name"] for tool in first["tools"]], ["write"])
        error = second["messages"][-1]
        self.assertEqual(error["role"], "tool")
        self.assertEqual(error["tool_call_id"], "call-bad")
        for part in ("write", "content", "string"):
            self.assertIn(part, error["content"])
        self.assertEqual(third["messages"][:3], second["messages"])
        self.assertEqual(third["messages"][-1], {
            "role": "tool", "tool_call_id": "call-good", "content": "Successfully wrote to note.txt",
        })


class ReadPageCliTests(unittest.TestCase):
    def test_cli_can_continue_a_limited_read(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "note.txt").write_bytes("甲\n乙\n丙\n".encode("utf-8"))
            status, stdout, stderr, requests = run_cli_prompt(
                directory, "每次最多读两行，读完 note.txt。",
                tool_response("read", "page-1", {"path": "note.txt", "limit": 2}),
                tool_response("read", "page-2", {"path": "note.txt", "offset": 3, "limit": 2}),
                text_response("读到了甲、乙、丙。"),
                options=("--tools", "read"),
            )

        self.assertEqual((status, stdout, stderr), (0, "读到了甲、乙、丙。\n", ""))
        first, second, third = requests
        parameters = first["tools"][0]["function"]["parameters"]
        self.assertEqual(parameters["required"], ["path"])
        for key in ("offset", "limit"):
            self.assertIn(key, parameters["properties"])
            self.assertEqual(parameters["properties"][key]["type"], "number")
        self.assertEqual(second["messages"][-1], {
            "role": "tool", "tool_call_id": "page-1", "content": "甲\n乙\n\n[Use offset=3 to continue.]",
        })
        self.assertEqual(third["messages"][-1], {
            "role": "tool", "tool_call_id": "page-2", "content": "丙\n",
        })


class LsLimitCliTests(unittest.TestCase):
    def test_ls_limit_is_optional_and_can_be_raised_by_the_model(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            docs = workspace / "docs"
            docs.mkdir()
            (docs / "a.txt").touch()
            (docs / "Beta").mkdir()
            (docs / "z.txt").touch()
            status, stdout, stderr, requests = run_cli_prompt(
                workspace, "列出 docs 中的全部条目",
                tool_response("ls", "ls-small", {"path": "docs", "limit": 2}),
                tool_response("ls", "ls-more", {"path": "docs", "limit": 4}),
                text_response("共三项。"),
            )
        self.assertEqual((status, stdout, stderr), (0, "共三项。\n", ""))
        functions = {t["function"]["name"]: t["function"] for t in requests[0]["tools"]}
        parameters = functions["ls"]["parameters"]
        self.assertIn("limit", parameters["properties"])
        self.assertEqual(parameters["properties"]["limit"]["type"], "number")
        self.assertNotIn("limit", parameters.get("required", []))
        self.assertEqual(requests[1]["messages"][-1], {
            "role": "tool", "tool_call_id": "ls-small",
            "content": "a.txt\nBeta/\n\n[2 entries limit reached. Use limit=4 for more]",
        })
        self.assertEqual(requests[2]["messages"][-1], {
            "role": "tool", "tool_call_id": "ls-more", "content": "a.txt\nBeta/\nz.txt",
        })


class SearchLimitCliTests(unittest.TestCase):
    def test_find_and_grep_expose_and_apply_limit(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            for name in ("a.txt", "b.txt", "c.txt"):
                (workspace / name).write_bytes(b"TODO\n")
            status, stdout, stderr, requests = run_cli_prompt(
                workspace, "查找文本文件和待办事项",
                tool_response("find", "files", {"pattern": "*.txt", "limit": 2}),
                tool_response("grep", "hits", {"pattern": "TODO", "limit": 2}),
                text_response("完成"),
                options=("--tools", "find,grep"),
            )
        self.assertEqual((status, stdout, stderr), (0, "完成\n", ""))
        for tool in requests[0]["tools"]:
            parameters = tool["function"]["parameters"]
            self.assertEqual(parameters["properties"]["limit"]["type"], "number")
            self.assertEqual(parameters["required"], ["pattern"])
        self.assertEqual(requests[1]["messages"][-1], {
            "role": "tool", "tool_call_id": "files",
            "content": "a.txt\nb.txt\n\n[2 results limit reached. Use limit=4 for more]",
        })
        self.assertEqual(requests[2]["messages"][-1], {
            "role": "tool", "tool_call_id": "hits",
            "content": "a.txt:1: TODO\nb.txt:1: TODO\n\n[2 matches limit reached. Use limit=4 for more]",
        })


class BashCliTests(unittest.TestCase):
    def test_bash_only_returns_success_and_failure_by_call_id(self):
        from water_agent.coding_agent.tools.shell.bash import resolve_bash_path

        try:
            resolve_bash_path()
        except FileNotFoundError as exc:
            self.skipTest(str(exc))
        with TemporaryDirectory() as directory:
            workspace = Path(directory) / "project space"
            workspace.mkdir()
            (workspace / "note.txt").write_bytes("你好\n".encode())
            status, stdout, stderr, requests = run_cli_prompt(
                directory, "运行命令",
                tool_response("bash", "ok", {"command": "cat note.txt", "timeout": 5}),
                tool_response("bash", "failed", {"command": "printf diagnostic >&2; exit 7"}),
                text_response("完成"),
                cwd=workspace, options=("--tools", "bash"),
            )
        self.assertEqual((status, stdout, stderr), (0, "完成\n", ""))
        definition, = requests[0]["tools"]
        self.assertEqual(definition["function"]["name"], "bash")
        parameters = definition["function"]["parameters"]
        self.assertEqual(parameters["required"], ["command"])
        self.assertEqual(parameters["properties"]["command"]["type"], "string")
        self.assertEqual(parameters["properties"]["timeout"]["type"], "number")
        self.assertEqual(requests[1]["messages"][-1], {
            "role": "tool", "tool_call_id": "ok", "content": "Exit code: 0\nstdout:\n你好\nstderr:\n",
        })
        error = requests[2]["messages"][-1]
        self.assertEqual(error["tool_call_id"], "failed")
        self.assertIn("Exit code: 7\nstdout:\n\nstderr:\ndiagnostic", error["content"])


class CliSettingsTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(Path, "home", return_value=root / "home"))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}))
        user = Path.home() / ".water_agent"
        user.mkdir(parents=True)
        self.trust = user / "trust.json"
        self.user = user / "settings.json"
        self.cwd = root / "work" / "app"
        self.project = self.cwd / ".water_agent" / "settings.json"
        self.project.parent.mkdir(parents=True)
        self.create = AsyncMock(return_value=text_response("完成"))
        self.factory = make_client_factory(self.create)

    def invoke(self, *options):
        argv = ["你好", "--cwd", str(self.cwd), *options]
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(argv, client_factory=self.factory)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_inherits_user_url_project_model_and_cli_no_tools(self):
        self.user.write_text('{"model_name":"user","base_url":"https://example.invalid/v1"}', encoding="utf-8")
        self.trust.write_text(json.dumps({str(self.cwd.parent): True}), encoding="utf-8")
        self.project.write_text('{"model_name":"project","enabled_tools":["read"]}', encoding="utf-8")

        self.assertEqual(self.invoke("--no-tools"), (0, "完成\n", ""))
        self.factory.assert_called_once_with(api_key="fake-key", base_url="https://example.invalid/v1")
        request = self.create.await_args.kwargs
        self.assertEqual(request["model"], "project")
        self.assertNotIn("tools", request)

    def test_default_cwd_uses_trusted_project_tool_list(self):
        self.trust.write_text(json.dumps({str(self.cwd): True}), encoding="utf-8")
        self.user.write_text('{"model_name":"user","enabled_tools":["ls"]}', encoding="utf-8")
        self.project.write_text('{"enabled_tools":["read"]}', encoding="utf-8")
        with chdir(self.cwd), redirect_stdout(io.StringIO()):
            status = main(["你好"], client_factory=self.factory)
        self.assertEqual(status, 0)
        request = self.create.await_args.kwargs
        self.assertEqual(request["model"], "user")
        self.assertEqual([t["function"]["name"] for t in request["tools"]], ["read"])

    def test_cli_overrides_trusted_settings(self):
        self.trust.write_text(json.dumps({str(self.cwd): True}), encoding="utf-8")
        self.project.write_text(
            '{"model_name":"project","base_url":"https://project.invalid","enabled_tools":["read"]}',
            encoding="utf-8",
        )
        result = self.invoke("--model", "cli", "--base-url", "https://cli.invalid", "--tools", "ls")
        self.assertEqual(result, (0, "完成\n", ""))
        self.factory.assert_called_once_with(api_key="fake-key", base_url="https://cli.invalid")
        request = self.create.await_args.kwargs
        self.assertEqual(request["model"], "cli")
        self.assertEqual([t["function"]["name"] for t in request["tools"]], ["ls"])

    def test_untrusted_project_is_skipped_before_parsing(self):
        self.user.write_text('{"model_name":"user","enabled_tools":["read"]}', encoding="utf-8")
        self.project.write_text("{broken", encoding="utf-8")
        for records in ({}, {str(self.cwd.parent): True, str(self.cwd): False}):
            with self.subTest(records=records):
                self.trust.write_text(json.dumps(records), encoding="utf-8")
                self.assertEqual(self.invoke(), (0, "完成\n", ""))
                request = self.create.await_args.kwargs
                self.assertEqual(request["model"], "user")
                self.assertEqual([t["function"]["name"] for t in request["tools"]], ["read"])

    def test_override_applies_only_to_this_invocation(self):
        self.user.write_text('{"model_name":"user"}', encoding="utf-8")
        self.project.write_text('{"model_name":"project"}', encoding="utf-8")
        for saved, flag, expected in ((False, "--approve", "project"), (True, "--no-approve", "user")):
            with self.subTest(flag=flag):
                content = json.dumps({str(self.cwd): saved})
                self.trust.write_text(content, encoding="utf-8")
                self.assertEqual(self.invoke(flag), (0, "完成\n", ""))
                self.assertEqual(self.create.await_args.kwargs["model"], expected)
                self.assertEqual(self.trust.read_text(encoding="utf-8"), content)

    def test_conflicting_trust_flags_are_rejected(self):
        with self.assertRaises(SystemExit) as caught:
            self.invoke("--model", "cli", "--approve", "--no-approve")
        self.assertEqual(caught.exception.code, 2)
        self.factory.assert_not_called()

    def test_missing_or_blank_model_stops_before_client_creation(self):
        for options in ((), ("--model", "  ")):
            with self.subTest(options=options):
                status, stdout, stderr = self.invoke(*options)
                self.assertEqual((status, stdout), (1, ""))
                self.assertIn("--model", stderr)
                self.factory.assert_not_called()

    def test_invalid_files_report_path_before_client_creation(self):
        for path in (self.trust, self.user, self.project):
            with self.subTest(path=path):
                self.trust.write_text(json.dumps({str(self.cwd): True}), encoding="utf-8")
                self.user.write_text("{}", encoding="utf-8")
                path.write_text("{broken", encoding="utf-8")
                status, stdout, stderr = self.invoke("--model", "cli")
                self.assertEqual((status, stdout), (1, ""))
                self.assertIn(str(path), stderr)
                self.factory.assert_not_called()

    def test_cli_context_is_one_system_message_before_original_prompt(self):
        (self.user.parent / "AGENTS.md").write_text("全局规范", encoding="utf-8")
        (self.cwd.parent / "AGENTS.md").write_text("项目规范", encoding="utf-8")
        (self.cwd / "AGENTS.md").write_text("模块规范", encoding="utf-8")

        self.assertEqual(self.invoke("--model", "test-model"), (0, "完成\n", ""))
        messages = self.create.await_args.kwargs["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertEqual(messages[1], {"role": "user", "content": "你好"})
        text = messages[0]["content"]
        self.assertLess(text.index("全局规范"), text.index("项目规范"))
        self.assertLess(text.index("项目规范"), text.index("模块规范"))

    def test_cli_context_missing_keeps_original_user_message(self):
        self.assertEqual(self.invoke("--model", "test-model"), (0, "完成\n", ""))
        self.assertEqual(self.create.await_args.kwargs["messages"], [{"role": "user", "content": "你好"}])

    def test_cli_attachments_keep_order_and_separate_system_message(self):
        first = self.cwd / "项目 说明.txt"
        second = self.cwd / "b.txt"
        first.write_text("第一份", encoding="utf-8")
        second.write_text("第二份", encoding="utf-8")
        (self.cwd / "AGENTS.md").write_text("项目规范", encoding="utf-8")

        result = self.invoke("@项目 说明.txt", "--model", "test-model", "@b.txt")
        self.assertEqual(result, (0, "完成\n", ""))
        system, user = self.create.await_args.kwargs["messages"]
        self.assertEqual(system["role"], "system")
        self.assertIn("项目规范", system["content"])
        self.assertEqual(user, {
            "role": "user",
            "content": (
                f'<file name="{first.as_posix()}">\n第一份\n</file>\n'
                f'<file name="{second.as_posix()}">\n第二份\n</file>\n你好'
            ),
        })

    def test_cli_attachments_missing_file_stops_before_client_creation(self):
        (self.cwd / "good.txt").write_text("可读", encoding="utf-8")
        status, stdout, stderr = self.invoke("--model", "test-model", "@good.txt", "@missing.txt")
        self.assertEqual((status, stdout), (1, ""))
        self.assertIn(str(self.cwd / "missing.txt"), stderr)
        self.factory.assert_not_called()

    def test_cli_attachments_reject_missing_prefix_or_empty_path(self):
        for invalid in ("note.txt", "@"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(SystemExit) as caught:
                    self.invoke("--model", "test-model", invalid)
                self.assertEqual(caught.exception.code, 2)
                self.factory.assert_not_called()

    def test_cli_attachments_do_not_drop_images_on_text_only_path(self):
        (self.cwd / "note.txt").write_text("附注", encoding="utf-8")
        (self.cwd / "photo.gif").write_bytes(b"GIF89a")
        status, stdout, stderr = self.invoke("--model", "test-model", "@note.txt", "@photo.gif")
        self.assertEqual((status, stdout), (1, ""))
        self.assertIn("图片", stderr)
        self.factory.assert_not_called()

    def test_cli_model_input_sends_text_and_images_in_file_order(self):
        import base64

        self.user.write_text('{"model_name":"demo","model_inputs":{"demo":["text","image"]}}', encoding="utf-8")
        (self.cwd / "AGENTS.md").write_text("项目说明", encoding="utf-8")
        gif = "R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=="
        png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        (self.cwd / "first.gif").write_bytes(base64.b64decode(gif))
        (self.cwd / "note.txt").write_text("说明", encoding="utf-8")
        (self.cwd / "last.png").write_bytes(base64.b64decode(png))

        result = self.invoke("@first.gif", "--no-tools", "@note.txt", "@last.png")
        self.assertEqual(result, (0, "完成\n", ""))
        request = self.create.await_args.kwargs
        self.assertEqual(request["model"], "demo")
        self.assertNotIn("tools", request)
        system, user = request["messages"]
        self.assertEqual(system["role"], "system")
        self.assertIn("项目说明", system["content"])
        folder = self.cwd.as_posix()
        self.assertEqual(user, {"role": "user", "content": [
            {"type": "text", "text": (
                f'<file name="{folder}/first.gif"></file>\n'
                f'<file name="{folder}/note.txt">\n说明\n</file>\n'
                f'<file name="{folder}/last.png"></file>\n你好'
            )},
            {"type": "image_url", "image_url": {"url": f"data:image/gif;base64,{gif}"}},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
        ]})

    def test_cli_model_input_override_is_per_invocation(self):
        self.user.write_text('{"model_name":"demo","model_inputs":{"demo":["text"]}}', encoding="utf-8")
        (self.cwd / "demo.gif").write_bytes(b"GIF89a")
        self.assertEqual(self.invoke("@demo.gif", "--model-input", "text,image"), (0, "完成\n", ""))
        self.assertEqual(self.invoke("@demo.gif")[0], 1)
        self.create.assert_awaited_once()

    def test_cli_model_input_does_not_follow_model_switch_or_override(self):
        self.user.write_text('{"model_name":"demo","model_inputs":{"demo":["text","image"]}}', encoding="utf-8")
        (self.cwd / "demo.gif").write_bytes(b"GIF89a")
        for options, model in ((("--model", "other"), "other"), (("--model-input", "text"), "demo")):
            with self.subTest(options=options):
                status, stdout, stderr = self.invoke("@demo.gif", *options)
                self.assertEqual((status, stdout), (1, ""))
                self.assertIn(model, stderr)
                self.assertIn("图片", stderr)
                self.factory.assert_not_called()

    def test_cli_model_input_respects_project_trust(self):
        self.project.write_text('{"model_inputs":{"demo":["text","image"]}}', encoding="utf-8")
        (self.cwd / "demo.gif").write_bytes(b"GIF89a")
        self.assertEqual(self.invoke("--model", "demo", "@demo.gif", "--no-approve")[0], 1)
        self.factory.assert_not_called()
        self.assertEqual(self.invoke("--model", "demo", "@demo.gif", "--approve")[0], 0)
        self.create.assert_awaited_once()

    def test_cli_bmp_uses_png_data_url_and_keeps_source(self):
        import base64

        from PIL import Image

        path = self.cwd / "red.bin"
        Image.new("RGB", (1, 1), "red").save(path, format="BMP")
        before = path.read_bytes()
        result = self.invoke("@red.bin", "--model", "demo", "--model-input", "text,image")
        self.assertEqual(result, (0, "完成\n", ""))
        text, image = self.create.await_args.kwargs["messages"][-1]["content"]
        self.assertEqual(text["text"], (
            f'<file name="{path.as_posix()}">[Image converted from image/bmp to image/png.]</file>\n你好'
        ))
        prefix, encoded = image["image_url"]["url"].split(",", 1)
        self.assertEqual(prefix, "data:image/png;base64")
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as decoded:
            self.assertEqual(decoded.format, "PNG")
            self.assertEqual(decoded.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(path.read_bytes(), before)

    def test_cli_truncated_bmp_stops_before_client_creation(self):
        from PIL import Image

        path = self.cwd / "broken.bmp"
        Image.new("RGB", (2, 2)).save(path, format="BMP")
        path.write_bytes(path.read_bytes()[:54])
        status, stdout, stderr = self.invoke("@broken.bmp", "--model", "demo", "--model-input", "text,image")
        self.assertEqual((status, stdout), (1, ""))
        self.assertIn(str(path), stderr)
        self.assertIn("BMP", stderr)
        self.factory.assert_not_called()

    def test_no_approve_keeps_agents_but_skips_project_settings_and_system_files(self):
        self.trust.write_text(json.dumps({str(self.cwd): True}), encoding="utf-8")
        self.user.write_text('{"model_name":"user-model"}', encoding="utf-8")
        self.project.write_text("{broken", encoding="utf-8")
        (self.project.parent / "SYSTEM.md").write_bytes(b"\xff")
        (self.project.parent / "APPEND_SYSTEM.md").write_text("项目追加指令", encoding="utf-8")
        (self.cwd / "AGENTS.md").write_text("普通项目规范", encoding="utf-8")

        self.assertEqual(self.invoke("--no-approve"), (0, "完成\n", ""))
        request = self.create.await_args.kwargs
        self.assertEqual(request["model"], "user-model")
        system, user = request["messages"]
        self.assertEqual(system["role"], "system")
        self.assertIn("普通项目规范", system["content"])
        self.assertNotIn("项目追加指令", system["content"])
        self.assertEqual(user, {"role": "user", "content": "你好"})

    def test_trusted_prompt_uses_user_fallback_before_project_context(self):
        self.trust.write_text(json.dumps({str(self.cwd.parent): True}), encoding="utf-8")
        (self.project.parent / "SYSTEM.md").write_text("项目基础", encoding="utf-8")
        (self.user.parent / "APPEND_SYSTEM.md").write_text("用户补充", encoding="utf-8")
        agents = self.cwd / "AGENTS.md"
        agents.write_text("先跑测试", encoding="utf-8")

        self.assertEqual(self.invoke("--model", "demo"), (0, "完成\n", ""))
        expected = (
            "项目基础\n\n<addendum>\n用户补充\n</addendum>\n\n"
            "<project_context>\nProject-specific instructions and guidelines:\n\n"
            f'<project_instructions path="{agents}">\n先跑测试\n</project_instructions>\n'
            "</project_context>"
        )
        self.assertEqual(self.create.await_args.kwargs["messages"], [
            {"role": "system", "content": expected},
            {"role": "user", "content": "你好"},
        ])

    def test_explicit_base_file_preserves_project_append_without_context_files(self):
        (self.project.parent / "SYSTEM.md").write_bytes(b"\xff")
        (self.project.parent / "APPEND_SYSTEM.md").write_text("项目补充", encoding="utf-8")
        (self.cwd / "base.md").write_text("本次基础", encoding="utf-8-sig")
        (self.cwd / "AGENTS.md").write_bytes(b"\xff")
        for flag in ("--no-context-files", "-nc"):
            with self.subTest(flag=flag):
                result = self.invoke("--model", "demo", "--approve", "--system-prompt", "base.md", flag)
                self.assertEqual(result, (0, "完成\n", ""))
                system, user = self.create.await_args.kwargs["messages"]
                self.assertEqual(system["content"], "本次基础\n\n<addendum>\n项目补充\n</addendum>")
                self.assertEqual(user["content"], "你好")

    def test_repeated_append_replaces_automatic_append_only(self):
        (self.user.parent / "SYSTEM.md").write_text("用户基础", encoding="utf-8")
        (self.user.parent / "APPEND_SYSTEM.md").write_bytes(b"\xff")
        (self.cwd / "extra.md").write_text("再总结", encoding="utf-8-sig")
        result = self.invoke(
            "--model", "demo", "--append-system-prompt", "先测试", "--append-system-prompt", "extra.md"
        )
        self.assertEqual(result, (0, "完成\n", ""))
        system, user = self.create.await_args.kwargs["messages"]
        self.assertEqual(system["content"], "用户基础\n\n<addendum>\n先测试\n\n再总结\n</addendum>")
        self.assertEqual(user["content"], "你好")

    def test_broken_selected_prompt_reports_path_before_creating_client(self):
        path = self.project.parent / "APPEND_SYSTEM.md"
        path.write_bytes(b"\xff")
        status, stdout, stderr = self.invoke("--model", "demo", "--approve")
        self.assertEqual((status, stdout), (1, ""))
        self.assertIn(str(path), stderr)
        self.assertIn("UTF-8", stderr)
        self.factory.assert_not_called()

    def test_child_denial_overrides_parent_trust_for_prompt_files(self):
        decisions = {str(self.cwd.parent): True, str(self.cwd): False}
        self.trust.write_text(json.dumps(decisions), encoding="utf-8")
        (self.project.parent / "SYSTEM.md").write_bytes(b"\xff")
        (self.user.parent / "SYSTEM.md").write_text("用户基础", encoding="utf-8")
        (self.project.parent / "APPEND_SYSTEM.md").write_text("项目补充", encoding="utf-8")
        (self.user.parent / "APPEND_SYSTEM.md").write_text("用户补充", encoding="utf-8")

        self.assertEqual(self.invoke("--model", "demo"), (0, "完成\n", ""))
        system, user = self.create.await_args.kwargs["messages"]
        self.assertEqual(system["content"], "用户基础\n\n<addendum>\n用户补充\n</addendum>")
        self.assertEqual(user["content"], "你好")


def stream_chunk(text=None, *, tool_calls=None, finish=None):
    delta = SimpleNamespace(content=text, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish)])


async def stream_response(*texts):
    for text in texts:
        yield stream_chunk(text)
    yield stream_chunk(finish="stop")


class CliInteractiveTests(unittest.TestCase):
    def setUp(self):
        self.cwd = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}))
        self.create = AsyncMock()
        self.factory = make_client_factory(self.create)
        self.stdout = self.enterContext(redirect_stdout(io.StringIO()))
        self.stderr = self.enterContext(redirect_stderr(io.StringIO()))

    def invoke(self, lines, *args):
        with patch.object(sys, "stdin", io.StringIO(lines)):
            return main(
                ["--interactive", "--cwd", str(self.cwd), *args],
                client_factory=self.factory,
            )

    def test_two_turns_share_project_settings_history_and_client(self):
        project = self.cwd / ".water_agent"
        project.mkdir()
        (project / "settings.json").write_text(
            json.dumps({"model_name": "demo", "base_url": "https://example.invalid/v1"}),
            encoding="utf-8",
        )
        self.create.side_effect = [text_response("记住了。"), text_response("小明。")]
        status = self.invoke(
            "我叫小明\n我叫什么？\n/exit\n",
            "--approve", "--no-tools", "--system-prompt", "简短回答", "-nc", "--no-stream",
        )

        self.assertEqual(status, 0)
        self.assertEqual(self.stderr.getvalue(), "")
        self.factory.assert_called_once_with(api_key="fake-key", base_url="https://example.invalid/v1")
        self.factory.return_value.close.assert_awaited_once()
        first, second = [call.kwargs for call in self.create.await_args_list]
        self.assertEqual(first, {"model": "demo", "messages": [
            {"role": "system", "content": "简短回答"},
            {"role": "user", "content": "我叫小明"},
        ]})
        self.assertEqual(second["messages"], [
            *first["messages"],
            {"role": "assistant", "content": "记住了。"},
            {"role": "user", "content": "我叫什么？"},
        ])
        self.assertEqual(self.stdout.getvalue().count("Agent：记住了。"), 1)
        self.assertEqual(self.stdout.getvalue().count("Agent：小明。"), 1)

    def test_eof_closes_session_without_a_model_request(self):
        self.assertEqual(self.invoke("", "--model", "demo"), 0)
        self.create.assert_not_awaited()
        self.factory.return_value.close.assert_awaited_once()

    def test_follow_up_keeps_workspace_tool_result(self):
        async def read_request():
            yield stream_chunk("我先读取。")
            function = SimpleNamespace(name="read", arguments='{"path":"note.txt"}')
            call = SimpleNamespace(index=0, id="read-1", function=function)
            yield stream_chunk(tool_calls=[call], finish="tool_calls")

        (self.cwd / "note.txt").write_text("蓝色", encoding="utf-8")
        self.create.side_effect = [
            read_request(),
            stream_response("读到了", "蓝色。"),
            stream_response("蓝色。"),
        ]
        status = self.invoke(
            "读 note.txt\n刚才读到了什么？\n/exit\n", "--model", "demo", "--tools", "read", "-nc",
        )
        self.assertEqual(status, 0)
        first, after_read, follow_up = [call.kwargs for call in self.create.await_args_list]
        self.assertTrue(all(req["stream"] for req in (first, after_read, follow_up)))
        self.assertEqual(self.stdout.getvalue(), (
            "你：Agent：我先读取。\n"
            "[执行中] read\n[已完成] read\n"
            "Agent：读到了蓝色。\n你：Agent：蓝色。\n你："
        ))
        self.assertEqual([tool["function"]["name"] for tool in first["tools"]], ["read"])
        self.assertEqual(after_read["messages"][-1], {
            "role": "tool", "tool_call_id": "read-1", "content": "蓝色",
        })
        self.assertEqual(follow_up["messages"], [
            *after_read["messages"],
            {"role": "assistant", "content": "读到了蓝色。"},
            {"role": "user", "content": "刚才读到了什么？"},
        ])
        self.factory.return_value.close.assert_awaited_once()

    def test_no_stream_still_reports_tool_failure_without_streaming_the_model(self):
        self.create.side_effect = [
            tool_response("read", "read-1", {"path": "missing.txt"}),
            text_response("文件不存在。"),
        ]
        status = self.invoke(
            "读文件\n/exit\n", "--model", "demo", "--tools", "read", "--no-stream", "-nc",
        )
        self.assertEqual(status, 0)
        first, second = [call.kwargs for call in self.create.await_args_list]
        for request in (first, second):
            self.assertNotIn("stream", request)
            self.assertNotIn("stream_options", request)
        self.assertEqual([m["role"] for m in second["messages"]], ["user", "assistant", "tool"])
        self.assertEqual(self.stdout.getvalue(), "你：[执行中] read\n[失败] read\nAgent：文件不存在。\n你：")

    def test_single_streamed_prompt_does_not_print_tool_status(self):
        async def read_request():
            function = SimpleNamespace(name="read", arguments='{"path":"note.txt"}')
            call = SimpleNamespace(index=0, id="read-1", function=function)
            yield stream_chunk(tool_calls=[call], finish="tool_calls")

        (self.cwd / "note.txt").write_text("蓝色", encoding="utf-8")
        status, out, err, requests = run_cli_prompt(
            self.cwd, "读文件", read_request(), stream_response("完成"),
            options=("--stream", "--tools", "read", "-nc"),
        )
        self.assertEqual((status, out, err), (0, "完成\n", ""))
        self.assertEqual(requests[1]["messages"][-1]["content"], "蓝色")

    def test_first_delta_is_visible_and_flushed_before_stream_finishes(self):
        snapshots = []

        async def chunks():
            yield stream_chunk()
            flush.reset_mock()
            yield stream_chunk("你好")
            snapshots.append((self.stdout.getvalue(), flush.call_count))
            yield stream_chunk("！\n", finish="stop")

        self.create.return_value = chunks()
        with patch.object(self.stdout, "flush", wraps=self.stdout.flush) as flush:
            status = self.invoke("你好\n/exit\n", "--model", "demo", "--no-tools")

        self.assertEqual(status, 0)
        self.assertEqual(snapshots[0][0], "你：Agent：你好")
        self.assertGreaterEqual(snapshots[0][1], 1)
        self.assertEqual(self.stdout.getvalue(), "你：Agent：你好！\n你：")
        self.assertEqual(self.create.await_args.kwargs["stream_options"], {"include_usage": True})

    def test_interrupted_stream_displays_partial_text_without_replaying_it(self):
        async def interrupted():
            yield stream_chunk("未完成")
            raise ConnectionError("连接断开")

        self.create.side_effect = [interrupted(), stream_response("已恢复")]
        status = self.invoke("开始\n重试\n/exit\n", "--model", "demo", "--no-tools")
        self.assertEqual(status, 0)
        self.assertEqual(self.stdout.getvalue(), "你：Agent：未完成\n错误：连接断开\n你：Agent：已恢复\n你：")
        self.assertEqual(self.create.await_args.kwargs["messages"], [
            {"role": "user", "content": "开始"},
            {"role": "user", "content": "重试"},
        ])
        self.factory.return_value.close.assert_awaited_once()

    def test_single_prompt_stream_has_no_prefix_or_duplicate_output(self):
        status, out, err, requests = run_cli_prompt(
            self.cwd, "你好", stream_response("你", "好"), options=("--stream", "--no-tools"),
        )
        self.assertEqual((status, out, err), (0, "你好\n", ""))
        self.assertTrue(requests[0]["stream"])

    def test_single_prompt_stream_error_ends_partial_line_and_returns_failure(self):
        async def interrupted():
            yield stream_chunk("部分内容")
            raise ConnectionError("流已断开")

        status, out, err, _ = run_cli_prompt(
            self.cwd, "你好", interrupted(), options=("--stream", "--no-tools"),
        )
        self.assertEqual((status, out, err), (1, "部分内容\n", "流已断开\n"))

    def test_missing_key_reports_startup_failure(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            self.assertEqual(self.invoke("/exit\n", "--model", "demo"), 1)
        self.assertIn("OPENAI_API_KEY", self.stderr.getvalue())
        self.factory.assert_not_called()

    def test_rejects_positional_input_before_opening_a_session(self):
        for args in (["你好"], ["@missing.txt"], ["你好", "@missing.txt"]):
            with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                self.invoke("/exit\n", "--model", "demo", *args)
            self.assertEqual(error.exception.code, 2)
        self.factory.assert_not_called()
