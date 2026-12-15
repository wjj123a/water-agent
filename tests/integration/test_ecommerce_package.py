"""Exercise the shipped folder through the existing local-package and GUI entry points."""

import json
import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from water_agent.agent.tools.executor import execute_tool_call
from water_agent.coding_agent.main import main
from water_agent.coding_agent.modes.gui import Desktop

PACK = Path(__file__).resolve().parents[2] / "packages/ecommerce"
TOOLS = {"shop_overview", "shop_sales_trend", "shop_products", "shop_inventory", "shop_refunds", "shop_ads"}
COMMANDS = {"/shop", "/shop-report", "/skill:shop-analysis"}


class EcommercePackageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.dict(os.environ, {"AGNES_API_KEY": "fake"}))
        self.pack = self.root / "电商 资源包"
        shutil.copytree(PACK, self.pack)
        self.demo = self.pack / "demo"
        self.settings = self.demo / ".water_agent/settings.json"
        self.send = AsyncMock()

    async def launch(self, *args, cwd=None):
        def client(**kwargs):
            return NS(chat=NS(completions=NS(create=self.send)), close=AsyncMock())

        with patch("water_agent.coding_agent.modes.gui.run_gui", return_value=0) as run:
            rc = main(["--gui", "--agnes", "--cwd", str(cwd or self.demo), *args], client_factory=client)
        self.assertEqual(rc, 0)
        live, directory, _ = run.call_args.args
        await self.enterAsyncContext(live)
        gui = Desktop(live, directory, stream=False)
        self.addAsyncCleanup(gui.close)
        return gui

    def check_state(self, state, enabled):
        commands = {item["name"] for item in state["commands"]}
        self.assertEqual(commands & COMMANDS, COMMANDS if enabled else set())
        self.assertEqual(set(state["tools"]) & TOOLS, TOOLS if enabled else set())
        if enabled:
            self.assertEqual(set(state["tools"]), TOOLS)

    async def test_project_trust_and_live_disable(self):
        gui = await self.launch("--no-approve")
        initial = await gui.command({"type": "state"})
        self.check_state(initial, False)
        self.assertIn("read", initial["tools"])
        self.check_state(await gui.command({"type": "trust", "choice": "once"}), True)
        await gui.command({"type": "prompt", "text": "/shop 1"})
        await gui.task
        state = await gui.command({"type": "state"})
        self.assertIn("1500.00", state["notice"])
        self.assertIn("模拟", state["notice"])
        self.assertEqual(state["messages"], [])
        self.send.assert_not_awaited()
        config = json.loads(self.settings.read_text(encoding="utf-8"))
        for enabled in (False, True):
            config["packages"][0]["enabled"] = enabled
            self.settings.write_text(json.dumps(config), encoding="utf-8")
            self.check_state(await gui.command({"type": "reload"}), enabled)
        restored = await gui.command({"type": "trust", "choice": "off"})
        self.check_state(restored, False)
        self.assertEqual(restored["tools"], initial["tools"])

    async def test_explicit_package_is_scoped_and_no_packages_wins(self):
        other = self.root / "normal"
        other.mkdir()
        active = await self.launch("--package", str(self.pack), "--tools", ",".join(sorted(TOOLS)), cwd=other)
        self.check_state(await active.command({"type": "state"}), True)
        plain = await self.launch(cwd=other)
        self.check_state(await plain.command({"type": "state"}), False)
        disabled = await self.launch("--approve", "--no-packages")
        self.check_state(await disabled.command({"type": "state"}), False)
        self.assertFalse(disabled.live.session.tools)

    async def test_six_metrics_reconcile(self):
        gui = await self.launch("--approve")
        tools = gui.live.session.tools

        async def query(name, **kwargs):
            result = json.loads((await tools["shop_" + name](**kwargs))[0]["text"])
            self.assertTrue(result["simulated"])
            self.assertEqual(result["end"], "2026-12-14")
            self.assertEqual(result["currency"], "CNY")
            return result

        overview = await query("overview")
        self.assertEqual(overview["gmv"], "11700.00")
        self.assertEqual(overview["previous_gmv"], "14000.00")
        self.assertEqual(overview["change_pct"], "-16.43")
        day = await query("overview", days=1)
        self.assertEqual((day["orders"], day["gmv"], day["net_sales"]), (25, "1500.00", "1380.00"))
        trend = (await query("sales_trend"))["rows"]
        self.assertEqual(len(trend), 7)
        self.assertEqual(trend[-1]["gmv"], day["gmv"])
        product = (await query("products"))["rows"][0]
        self.assertEqual((product["sku"], product["gmv_delta"]), ("A", "-3000.00"))
        inventory = (await query("inventory"))["rows"]
        self.assertEqual([r["sku"] for r in inventory if r["shortage"]], ["A"])
        refunds = await query("refunds", days=1)
        self.assertEqual((refunds["refunds"], refunds["refund_pct"]), (2, "8.00"))
        ads = await query("ads", days=1)
        self.assertEqual((ads["ad_gmv"], ads["spend"], ads["roas"]), ("420.00", "85.00", "4.94"))

    async def test_no_sales_and_no_ad_spend_do_not_produce_fictitious_ratios(self):
        daily = self.pack / "data/daily.csv"
        rows = daily.read_text(encoding="utf-8").splitlines()
        for index in range(1, len(rows)):
            day, sku, *_ = rows[index].split(",")
            rows[index] = f"{day},{sku},0,0,0,0"
        daily.write_text("\n".join(rows), encoding="utf-8")
        gui = await self.launch("--approve")
        tools = gui.live.session.tools
        for name, field in (
            ("shop_overview", "change_pct"),
            ("shop_ads", "roas"),
            ("shop_refunds", "refund_pct"),
        ):
            self.assertIsNone(json.loads((await tools[name]())[0]["text"])[field])
        inventory = json.loads((await tools["shop_inventory"]())[0]["text"])
        self.assertTrue(all(row["cover_days"] is None and not row["shortage"] for row in inventory["rows"]))

    async def test_invalid_tool_inputs_are_errors(self):
        gui = await self.launch("--approve")
        session = gui.live.session
        definitions = {tool["name"]: tool for tool in session.tool_definitions}
        for args in ({"days": 0}, {"days": True}, {"days": 8}, {"days": "7"}, {"path": "private.csv"}):
            call = {"type": "tool_call", "name": "shop_overview", "id": "t1", "arguments": args}
            result = await execute_tool_call(call, session.tools, definitions, extensions=session.extensions)
            self.assertTrue(result["is_error"], args)

    async def test_damaged_snapshot_rejected_without_replacing_live_session(self):
        gui = await self.launch("--approve")
        original = gui.live.session
        daily = self.pack / "data/daily.csv"
        rows = daily.read_text(encoding="utf-8").splitlines()
        for changed in [rows[:-1], [*rows, rows[-1]], [*rows[:-1], "2026-12-14,C,1,2,0,0"]]:
            daily.write_text("\n".join(changed), encoding="utf-8")
            with self.assertRaises(ValueError):
                await gui.command({"type": "reload"})
            self.assertIs(gui.live.session, original)
            self.assertIn("11700.00", str(await original.tools["shop_overview"]()))

    async def test_template_skill_and_scripted_model_round_trip(self):
        gui = await self.launch("--approve")
        call = NS(id="t1", type="function", function=NS(name="shop_overview", arguments='{"days":1}'))

        def response(text, calls):
            return NS(
                choices=[
                    NS(
                        message=NS(content=text, tool_calls=calls),
                        finish_reason="tool_calls" if calls else "stop",
                    )
                ]
            )

        self.send.side_effect = [response(None, [call]), response("模拟日报", []), response("诊断", [])]
        await gui.live.session.prompt("/shop-report 关注退款", stream_text=False)
        first, second = self.send.await_args_list
        self.assertIn("关注退款", first.kwargs["messages"][-1]["content"])
        self.assertEqual({t["function"]["name"] for t in first.kwargs["tools"]}, TOOLS)
        receipt = second.kwargs["messages"][-1]
        self.assertEqual(receipt["tool_call_id"], "t1")
        self.assertIn("1380.00", receipt["content"])
        await gui.live.session.prompt("/skill:shop-analysis 库存", stream_text=False)
        self.assertIn("shop_inventory", self.send.await_args.kwargs["messages"][-1]["content"])
