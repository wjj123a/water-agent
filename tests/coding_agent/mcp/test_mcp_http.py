import asyncio
import io
import json
import os
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from water_agent import McpServer, create_agent, load_mcp_config
from water_agent.coding_agent.main import main

TOOL = "mcp__math__add"
HEADERS = {"Authorization": "Bearer ${MCP_TOKEN}", "X-Tenant": "demo"}


class Endpoint(BaseHTTPRequestHandler):
    """单端点同时返回 JSON 和 SSE，记录客户端实际发送的数据。"""

    def log_message(self, *args):
        pass

    def respond(self, status, body=b"", content_type="application/json", session=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if session:
            self.send_header("Mcp-Session-Id", "session-test")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.respond(405)

    def do_DELETE(self):
        self.server.requests.append(("DELETE", self.headers, {}))
        self.respond(204)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        method = request["method"]
        params = request.get("params", {})
        self.server.requests.append((method, self.headers, params))
        if self.path != "/mcp":
            return self.respond(404)
        if self.headers.get("Authorization") != "Bearer test-secret":
            return self.respond(401, b"rejected test-secret")
        if method == "initialize":
            result = {"protocolVersion": params["protocolVersion"], "serverInfo": {"name":"math","version":"1"},
                      "capabilities": {"tools":{}, "resources":{}, "prompts":{}}}
        elif method == "notifications/initialized":
            return self.respond(202)
        elif method == "tools/list":
            result = {"tools":[{"name":"add","inputSchema":{"type":"object"}}]}
        elif method == "tools/call":
            if self.server.fail_call:
                return self.respond(503, b"test-secret")
            result = {"content":[{"type":"text","text":str(sum(params["arguments"].values()))}]}
        elif method == "resources/list":
            result = {"resources":[{"uri":"math://info/add","name":"add"}]}
        elif method == "resources/read":
            result = {"contents":[{"uri":params["uri"], "text":"加法说明"}]}
        elif method == "prompts/list":
            result = {"prompts":[{"name":"explain","arguments":[{"name":"topic","required":True}]}]}
        elif method == "prompts/get":
            result = {"messages":[{"role":"user","content":{"type":"text","text":params["arguments"]["topic"]}}]}
        else:
            return self.respond(400)
        body = json.dumps({"jsonrpc":"2.0", "id":request["id"], "result":result}).encode()
        if method == "tools/call":
            return self.respond(200, b"event: message\ndata: " + body + b"\n\n", "text/event-stream")
        self.respond(200, body, session=method == "initialize")


def reply(tool=False):
    function = SimpleNamespace(name=TOOL, arguments='{"a":7,"b":5}')
    message = SimpleNamespace(content=None if tool else "完成",
                              tool_calls=[SimpleNamespace(id="original-id", function=function)] if tool else [])
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if tool else "stop")])


class HttpMcpTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY":"fake", "MCP_TOKEN":"test-secret"}))
        self.http = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Endpoint))
        self.http.requests = []
        self.http.fail_call = False
        thread = threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.http.shutdown)
        self.url = f"http://127.0.0.1:{self.http.server_port}/mcp"
        self.path = self.root / "mcp.json"
        self.create = AsyncMock()
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)),
                                      close=AsyncMock())
        self.factory = Mock(return_value=self.client)

    def configure(self, **entry):
        self.path.write_text(json.dumps({"mcpServers":{"math":entry}}), encoding="utf-8")
        return load_mcp_config(self.path)

    def agent(self, tools=(TOOL,)):
        return create_agent("test", cwd=self.root, persist=False, client_factory=self.factory,
                            enabled_tools=list(tools), mcp_servers={"math":McpServer(url=self.url, headers=HEADERS)})

    def test_config_selects_transport_and_preserves_stdio(self):
        for options in ({}, {"type":"http"}, {"type":"streamable-http"}):
            server = self.configure(url=self.url, headers=HEADERS, timeout=5, **options)["math"]
            self.assertEqual(server, McpServer(url=self.url, headers=HEADERS, timeout=5))
            self.assertNotIn("test-secret", repr(server))
        self.assertEqual(self.configure(command="python", args=["server.py"])["math"],
                         McpServer("python", ("server.py",)))
        self.assertEqual(self.configure(url="https://example.org/mcp")["math"].url, "https://example.org/mcp")

    def test_invalid_transport_options_are_rejected(self):
        for entry in ({"url":"http://example.org/mcp"}, {"url":"file:///tmp/server"},
                      {"url":"https://user:secret@example.org/mcp"}, {"url":self.url, "type":"stdio"},
                      {"url":self.url,"type":"sse"}, {"url":self.url,"args":[]}, {"type":"http","command":"python"},
                      {"url":self.url,"command":"python"}, {"url":self.url,"headers":{"bad":"a\nb"}},
                      {"url":self.url,"headers":{"Mcp-Session-Id":"override"}}, {"url":self.url,"timeout":0}):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                self.configure(**entry)

    async def test_json_and_sse_session_reused_for_all_capabilities_and_deleted(self):
        self.create.side_effect = [reply(True), reply()]
        async with self.agent() as agent:
            self.assertEqual((await agent.mcp.list_resources())[0]["name"], "add")
            self.assertEqual((await agent.prompt("/mcp-read math math://info/add")).text, "加法说明")
            await agent.prompt("/mcp-prompt math explain topic=相加")
        first, second = [c.kwargs for c in self.create.await_args_list]
        self.assertEqual(first["messages"][-1]["content"], "相加")
        self.assertEqual([item["function"]["name"] for item in first["tools"]], [TOOL])
        self.assertEqual(second["messages"][-1], {"role":"tool","tool_call_id":"original-id","content":"12"})
        self.assertNotIn("test-secret", str(self.create.await_args_list))
        calls = self.http.requests
        self.assertEqual([r[0] for r in calls], ["initialize","notifications/initialized","tools/list",
                         "resources/list","resources/read","prompts/list","prompts/get","tools/call","DELETE"])
        self.assertEqual(calls[-2][2]["name"], "add")
        for method, headers, _ in calls:
            self.assertEqual(headers["Authorization"], "Bearer test-secret")
            self.assertEqual(headers["X-Tenant"], "demo")
            if method != "initialize":
                self.assertEqual(headers["Mcp-Session-Id"], "session-test")

    async def test_explicit_preview_opens_and_closes_temporary_http_connection(self):
        async with self.agent([]) as agent:
            self.assertEqual(self.http.requests, [])
            await agent.mcp.list_resources()
            self.assertEqual(self.http.requests[-1][0], "DELETE")
        self.create.assert_not_awaited()

    async def test_stdio_and_http_same_tool_name_are_routed_independently(self):
        script = Path(__file__).resolve().parents[3] / "examples" / "mcp" / "math_server.py"
        local = "mcp__local__add"
        servers = {"local": McpServer("python", (str(script),)), "math": McpServer(url=self.url, headers=HEADERS)}
        self.create.side_effect = [reply(True), reply()]
        async with create_agent("test", cwd=self.root, persist=False, client_factory=self.factory,
                                enabled_tools=[local, TOOL], mcp_servers=servers) as agent:
            self.assertEqual((await agent.mcp.read_resource("local", "math://double/7"))[0]["text"], "14")
            await agent.prompt("计算")
        first = self.create.await_args_list[0].kwargs
        self.assertEqual([t["function"]["name"] for t in first["tools"]], [local, TOOL])
        self.assertEqual(sum(method == "tools/call" for method, _, _ in self.http.requests), 1)
        self.assertNotIn("resources/read", [method for method, _, _ in self.http.requests])

    async def test_invalid_environment_header_never_sent_or_printed(self):
        os.environ["MCP_TOKEN"] = "bad-secret\nX-Other: value"
        with self.assertRaises(RuntimeError) as error:
            async with self.agent():
                self.fail("拒绝包含换行符的请求头")
        self.assertNotIn("bad-secret", str(error.exception))
        self.assertEqual(self.http.requests, [])

    async def test_environment_resolved_only_for_selected_servers(self):
        os.environ.pop("MCP_TOKEN")
        async with self.agent(["read"]):
            pass
        self.factory.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "MCP_TOKEN"):
            async with self.agent():
                self.fail("缺少凭据")
        self.assertEqual(self.http.requests, [])
        self.factory.assert_not_called()

    def test_cli_authentication_failure_reports_status_without_credentials(self):
        self.configure(url=self.url, headers=HEADERS)
        os.environ["MCP_TOKEN"] = "invalid-secret"
        with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()) as output:
            code = main(["--cwd", str(self.root), "--model", "test", "--no-session", "-nc",
                         "--mcp-config","mcp.json","--tools",TOOL,"计算"], client_factory=self.factory)
        self.assertEqual(code, 1)
        self.assertIn("401", err.getvalue())
        self.assertNotIn("secret", err.getvalue() + output.getvalue())
        self.factory.assert_not_called()

    async def test_http_failure_is_tool_error_and_never_replays(self):
        self.http.fail_call = True
        self.create.side_effect = [reply(True), reply()]
        async with self.agent() as agent:
            await agent.prompt("计算")
            result = agent.messages[2]
        self.assertTrue(result["is_error"])
        self.assertEqual(result["tool_call_id"], "original-id")
        self.assertIn("503", result["content"][0]["text"])
        self.assertNotIn("test-secret", str(result))
        self.assertEqual(sum(method == "tools/call" for method, _, _ in self.http.requests), 1)

    async def test_cancel_still_releases_http_session(self):
        with self.assertRaises(asyncio.CancelledError):
            async with self.agent():
                raise asyncio.CancelledError()
        self.assertEqual(self.http.requests[-1][0], "DELETE")
