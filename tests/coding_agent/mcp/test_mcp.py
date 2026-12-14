import asyncio
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent import McpServer, create_agent
from water_agent.coding_agent.main import main
from water_agent.coding_agent.mcp.config import load_mcp_config

NAME = "mcp__math__add"
EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "mcp"

# 在独立进程里记录真实的 stdio 请求，模拟分页、服务错误和正常退出。
SERVER = """
import json, sys
from pathlib import Path

assert not __import__('os').environ.get('AGNES_API_KEY')
for line in sys.stdin:
    request = json.loads(line)
    with open('requests.jsonl', 'a', encoding='utf-8') as file:
        file.write(line)
    method = request['method']
    if 'id' not in request:
        continue
    if method == 'initialize':
        result = {'protocolVersion':request['params']['protocolVersion'], 'capabilities':{'tools':{}},
                  'serverInfo':{'name':'test', 'version':'1'}}
    elif method == 'tools/list':
        if request.get('params', {}).get('cursor') == 'more':
            schema = {'type':'object','properties':{'a':{'type':'integer'},'b':{'type':'integer'}},
                      'required':['a','b'], 'additionalProperties':False}
            result = {'tools':[{'name':'add','description':'两数相加','inputSchema':schema}]}
        else:
            result = {'tools':[{'name':'other','inputSchema':{'type':'object'}}], 'nextCursor':'more'}
    elif method == 'tools/call':
        args = request['params']['arguments']
        failed = args['a'] < 0
        text = 'negative input' if failed else str(args['a'] + args['b'])
        result = {'content':[{'type':'text','text':text}],'isError':failed}
    else:
        raise AssertionError(method)
    print(json.dumps({'jsonrpc':'2.0','id':request['id'],'result':result}), flush=True)
Path('closed').touch()
"""


def reply(arguments=None, name=NAME):
    calls = []
    if arguments is not None:
        function = SimpleNamespace(name=name, arguments=json.dumps(arguments))
        calls.append(SimpleNamespace(id="r", function=function))
    message = SimpleNamespace(content=None if calls else "完成", tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")])


class _McpCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "fake", "AGNES_API_KEY": "fake"}))
        (self.root / "server.py").write_text(SERVER, encoding="utf-8")
        self.servers = {"math": McpServer(sys.executable, ("-X", "utf8", "server.py"))}
        self.create = AsyncMock()
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)),
                                      close=AsyncMock())
        self.factory = Mock(return_value=self.client)

    def agent(self, tools=(NAME,), **options):
        return create_agent("test", cwd=self.root, persist=False, client_factory=self.factory,
                            mcp_servers=self.servers, enabled_tools=list(tools), **options)

    def requests(self):
        return [json.loads(line) for line in (self.root / "requests.jsonl").read_text(encoding="utf-8").splitlines()]


class McpTests(_McpCase):
    async def test_paginated_discovery_and_real_call_preserve_model_id_and_hooks(self):
        events = []

        def register(api):
            api.on("tool_call", events.append)
            api.on("tool_result", events.append)

        self.create.side_effect = [reply({"a": 7, "b": 5}), reply()]
        async with self.agent(extensions=[register]) as agent:
            self.assertEqual((await agent.prompt("计算")).text, "完成")
        first, second = [c.kwargs for c in self.create.await_args_list]
        self.assertEqual([t["function"]["name"] for t in first["tools"]], [NAME])
        self.assertEqual(first["tools"][0]["function"]["parameters"]["properties"]["a"]["type"], "integer")
        self.assertEqual(second["messages"][-1], {"role": "tool", "tool_call_id": "r", "content": "12"})
        requests = self.requests()
        self.assertEqual([r["method"] for r in requests], [
            "initialize", "notifications/initialized", "tools/list", "tools/list", "tools/call"])
        self.assertEqual(requests[-1]["params"]["name"], "add")
        self.assertEqual(requests[-1]["params"]["arguments"], {"a": 7, "b": 5})
        self.assertEqual([e["type"] for e in events], ["tool_call", "tool_result"])
        self.assertEqual(events[0]["tool_name"], NAME)
        self.assertTrue((self.root / "closed").exists())

    async def test_validation_and_hook_block_before_call_and_server_error_is_recoverable(self):
        def register(api):
            api.on("tool_call", lambda event: {"block": event["arguments"]["a"] == 0, "reason": "blocked"})

        self.create.side_effect = [reply({"a": a, "b": 5}) for a in (True, 0, -1)] + [reply()]
        async with self.agent(extensions=[register]) as agent:
            await agent.prompt("测试失败")
            results = [m for m in agent.messages if m["role"] == "tool_result"]
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r["is_error"] and r["tool_call_id"] == "r" for r in results))
        self.assertIn("blocked", results[1]["content"][0]["text"])
        self.assertIn("negative input", results[2]["content"][0]["text"])
        self.assertEqual(sum(r["method"] == "tools/call" for r in self.requests()), 1)

    async def test_unselected_servers_never_start(self):
        self.servers["math"] = McpServer("missing-executable-for-test")
        for tools in ([], ["read"], ["mcp__other__add"]):
            self.create.return_value = reply()
            async with self.agent(tools) as agent:
                await agent.prompt("你好")
            self.assertNotIn(NAME, str(self.create.await_args.kwargs.get("tools", [])))

    async def test_failed_second_server_closes_first_before_model_request(self):
        self.servers["bad"] = McpServer(sys.executable, ("-c", "pass"))
        with self.assertRaisesRegex(RuntimeError, "bad"):
            async with self.agent([NAME, "mcp__bad__test"]):
                self.fail("启动失败应终止会话")
        self.assertTrue((self.root / "closed").exists())
        self.factory.assert_not_called()

    async def test_cancel_closes_server_without_wrapping_cancellation(self):
        with self.assertRaises(asyncio.CancelledError):
            async with self.agent():
                raise asyncio.CancelledError()
        self.assertTrue((self.root / "closed").exists())

    def test_cli_runs_example_through_official_server(self):
        (self.root / "examples" / "mcp").mkdir(parents=True)
        for name in ("math_server.py", "mcp.json"):
            (self.root / "examples" / "mcp" / name).write_bytes((EXAMPLE / name).read_bytes())
        self.create.side_effect = [reply({"a": 7, "b": 5}), reply()]
        with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as err:
            code = main(["--cwd", str(self.root), "--model", "test", "--no-session", "-nc",
                         "--mcp-config", "examples/mcp/mcp.json", "--tools", NAME, "计算"], client_factory=self.factory)
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(output.getvalue().strip(), "完成")
        self.assertEqual(self.create.await_args.kwargs["messages"][-1]["content"], "12")

    def test_reject_bad_config_before_starting_any_server(self):
        path = self.root / "mcp.json"
        for entry in ({"command": ""}, {"command": "python", "args": "server.py"},
                      {"command": "python", "timeout": -1}, {"command": "python", "url": "https://example.org"}):
            path.write_text(json.dumps({"mcpServers": {"math": entry}}), encoding="utf-8")
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                load_mcp_config(path)


CONTEXT_SERVER = """
import json, sys

for line in sys.stdin:
    request = json.loads(line)
    with open('requests.jsonl', 'a', encoding='utf-8') as file:
        file.write(line)
    if 'id' not in request:
        continue
    method = request['method']
    params = request.get('params', {})
    if method == 'initialize':
        result = {'protocolVersion':params['protocolVersion'], 'capabilities':{'resources':{}, 'prompts':{}},
                  'serverInfo':{'name':'test', 'version':'1'}}
    elif method == 'resources/list':
        if params.get('cursor') == 'more':
            result = {'resources':[{'name':'two','uri':'math://guide/two'}]}
        else:
            result = {'resources':[{'name':'one','uri':'math://guide/one'}], 'nextCursor':'more'}
    elif method == 'resources/templates/list':
        result = {'resourceTemplates':[{'name':'double','uriTemplate':'math://double/{number}'}]}
    elif method == 'resources/read':
        uri = params['uri']
        result = {'contents':[{'uri':uri, 'blob':'AQI='} if uri.endswith('blob') else {'uri':uri,'text':'14'}]}
    elif method == 'prompts/list':
        if not params.get('cursor'):
            result = {'prompts':[], 'nextCursor':'next'}
        else:
            result = {'prompts':[{'name':'demo','arguments':[{'name':'topic','required':True}]}]}
    elif method == 'prompts/get':
        topic = params['arguments']['topic']
        result = {'messages':[{'role':role,'content':{'type':'text','text':text}}
                  for role, text in [('user','例题'),('assistant','示范'),('user',topic)]]}
    else:
        raise AssertionError(method)
    print(json.dumps({'jsonrpc':'2.0','id':request['id'],'result':result}), flush=True)
"""


class McpContextTests(_McpCase):
    def setUp(self):
        super().setUp()
        (self.root / "server.py").write_text(CONTEXT_SERVER, encoding="utf-8")

    async def test_local_catalogs_and_read_are_on_demand_and_leave_history_empty(self):
        async with self.agent(["read_mcp_resource"]) as agent:
            result = await agent.prompt("/mcp-resources")
            self.assertEqual([r["method"] for r in self.requests()], [
                "initialize", "notifications/initialized", "resources/list", "resources/list"])
            self.assertEqual([r["name"] for r in json.loads(result.text)], ["one", "two"])
            templates = await agent.mcp.list_resource_templates("math")
            self.assertEqual(templates[0]["uriTemplate"], "math://double/{number}")
            prompts = json.loads((await agent.prompt("/mcp-prompts math")).text)
            self.assertEqual(prompts[0]["server"], "math")
            self.assertTrue(prompts[0]["arguments"][0]["required"])
            self.assertNotIn("resources/read", [r["method"] for r in self.requests()])
            self.assertEqual((await agent.prompt("/mcp-read math math://double/7")).text, "14")
            self.assertFalse(agent.messages)
        self.create.assert_not_awaited()

    async def test_resource_tools_are_scoped_and_preserve_model_id_and_hooks(self):
        args = {"server": "math", "uri": "math://double/7"}
        events = []
        self.create.side_effect = [reply(args, "read_mcp_resource"), reply()]
        async with self.agent(["read_mcp_resource"], extensions=[lambda api: api.on("tool_call", events.append)]) as agent:
            await agent.prompt("读取")
        first, second = [c.kwargs for c in self.create.await_args_list]
        self.assertEqual([t["function"]["name"] for t in first["tools"]], ["read_mcp_resource"])
        self.assertEqual(events[0]["arguments"], args)
        self.assertEqual(second["messages"][-1], {"role":"tool", "tool_call_id":"r", "content":"14"})

    async def test_resource_listing_tools_aggregate_pages_without_reading(self):
        tools = ["list_mcp_resources", "list_mcp_resource_templates"]
        self.create.side_effect = [reply({}, tools[0]), reply({"server":"math"}, tools[1]), reply()]
        async with self.agent(tools) as agent:
            await agent.prompt("目录")
        results = [json.loads(c.kwargs["messages"][-1]["content"]) for c in self.create.await_args_list[1:]]
        self.assertEqual([r["server"] for r in results[0]], ["math", "math"])
        self.assertEqual(results[1][0]["uriTemplate"], "math://double/{number}")
        self.assertNotIn("resources/read", [r["method"] for r in self.requests()])

    async def test_prompt_multiple_roles_persist_expanded_messages_without_recursive_commands(self):
        self.create.return_value = reply()
        async with create_agent("test", cwd=self.root, mcp_servers=self.servers, client_factory=self.factory) as agent:
            await agent.prompt('/mcp-prompt math demo topic="/mcp-read math math://double/7"')
            path = agent.session_file
        sent = self.create.await_args.kwargs
        self.assertNotIn("tools", sent)
        self.assertEqual(sent["messages"], [
            {"role":"user","content":"例题"}, {"role":"assistant","content":"示范"},
            {"role":"user","content":"/mcp-read math math://double/7"}])
        saved = [r["message"] for r in map(json.loads, path.read_bytes().splitlines()) if r["type"] == "message"]
        self.assertEqual([m["role"] for m in saved], ["user","assistant","user","assistant"])
        self.assertEqual(saved[2]["content"][0]["text"], sent["messages"][2]["content"])
        self.assertNotIn("resources/read", [r["method"] for r in self.requests()])

    async def test_invalid_arguments_and_unsupported_content_leave_session_usable(self):
        async with self.agent(["read_mcp_resource"]) as agent:
            for line in ("/mcp-prompt math missing", "/mcp-prompt math demo", "/mcp-prompt math demo wrong=1",
                         "/mcp-prompt math demo topic=x topic=y", "/mcp-read other math://double/7",
                         "/mcp-read math math://guide/blob"):
                with self.subTest(line=line), self.assertRaises(ValueError):
                    await agent.prompt(line)
            self.assertNotIn("prompts/get", [r["method"] for r in self.requests()])
            preview = await agent.mcp.get_prompt("math", "demo", {"topic":"7 + 5"})
            self.assertEqual(preview[-1]["content"][0]["text"], "7 + 5")
            self.assertEqual(agent.messages, [])
        self.create.assert_not_awaited()

    async def test_no_configuration_does_not_send_commands_to_model(self):
        async with create_agent("test", cwd=self.root, persist=False, client_factory=self.factory) as agent:
            with self.assertRaisesRegex(ValueError, "MCP"):
                await agent.prompt("/mcp-prompt math demo topic=private")
        self.create.assert_not_awaited()

    async def test_real_fastmcp_example_resources_and_prompt(self):
        self.servers["math"] = McpServer("python", (str(EXAMPLE / "math_server.py"),))
        self.create.return_value = reply()
        async with self.agent([NAME]) as agent:
            self.assertEqual((await agent.mcp.list_resources())[0]["uri"], "math://guide/addition")
            self.assertIn("减法", (await agent.prompt("/mcp-read math math://guide/addition")).text)
            self.assertEqual((await agent.mcp.read_resource("math", "math://double/7"))[0]["text"], "14")
            await agent.prompt("/mcp-prompt math explain_add a=7 b=5")
        self.assertEqual(self.create.await_args.kwargs["messages"][-1]["content"], "请解释 7 + 5 的计算过程，并用减法验算。")
