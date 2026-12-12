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

from app import run_prompt
from main import main


def make_client_factory(create):
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        close=AsyncMock(),
    )
    return Mock(return_value=client)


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
        with TemporaryDirectory() as directory, patch("main.run_prompt", wraps=run_prompt) as run:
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

        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}, clear=True):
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

        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}, clear=True):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = main(["Say hello.", "--model", "test-model"], client_factory=factory)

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
        from tools.bash import resolve_bash_path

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
