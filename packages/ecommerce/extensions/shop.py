"""电商分析资源包。注册时一次性读取包内模拟快照，查询只使用内存。"""

import csv
import json
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import NamedTuple

from water_agent import ExtensionAPI

DATA = Path(__file__).resolve().parents[1] / "data"


class Product(NamedTuple):
    name: str
    price: int
    stock: int


class Day(NamedTuple):
    orders: int
    refunds: int
    ad_orders: int
    spend: int


def read_rows(filename: str, columns: str):
    path = DATA / filename
    if DATA.is_symlink() or DATA.is_junction() or path.is_symlink() or not path.is_file():
        raise ValueError("模拟数据必须是包内普通文件")
    header = columns.split(",")
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != header:
            raise ValueError(f"{filename} 表头错误")
        for row in reader:
            if len(row) != len(header) or not all(cell.strip() for cell in row):
                raise ValueError(f"{filename} 第 {reader.line_num} 行缺少字段或多列")
            yield row


def count(text: str) -> int:
    if not text.isascii() or not text.isdecimal() or len(text) > 10:
        raise ValueError("金额和数量必须为非负整数，金额单位为分")
    return int(text)


def snapshot():
    products = {}
    for sku, name, price, stock in read_rows("products.csv", "sku,name,price_fen,stock"):
        if sku in products:
            raise ValueError("商品 SKU 重复")
        products[sku] = Product(name, count(price), count(stock))

    daily = {}
    for day, sku, *values in read_rows("daily.csv", "date,sku,orders,refunds,ad_orders,spend_fen"):
        key = (date.fromisoformat(day), sku)
        row = Day(*map(count, values))
        if sku not in products or key in daily or max(row.refunds, row.ad_orders) > row.orders:
            raise ValueError("未知商品、日记录重复或退款/广告订单超过总订单")
        daily[key] = row
    if not daily:
        raise ValueError("模拟快照为空")
    end = max(day for day, _ in daily)
    days = [end - timedelta(days=n) for n in reversed(range(14))]
    if daily.keys() != {(day, sku) for day in days for sku in products}:
        raise ValueError("每个商品必须提供完整的连续 14 天数据，零销量请填 0")
    return products, daily, days


def money(fen: int) -> str:
    return f"{Decimal(fen) / 100:.2f}"


def ratio(numerator: int, denominator: int) -> str | None:
    if denominator == 0:
        return None
    return str((Decimal(numerator) / denominator).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def validate(arguments: object) -> dict:
    if not isinstance(arguments, dict) or arguments.keys() - {"days"}:
        raise ValueError("只接受 days 参数")
    days = arguments.get("days", 7)
    if type(days) is not int or not 1 <= days <= 7:
        raise ValueError("days 必须是 1 到 7 的整数")
    return {"days": days}


class Shop:
    def __init__(self):
        self.products, self.daily, self.dates = snapshot()

    def totals(self, period: list[date], sku: str | None = None) -> dict:
        orders = gmv = refunds = returned = ad_gmv = spend = 0
        for day in period:
            for code in self.products if sku is None else [sku]:
                row = self.daily[day, code]
                price = self.products[code].price
                orders += row.orders
                gmv += row.orders * price
                refunds += row.refunds
                returned += row.refunds * price
                ad_gmv += row.ad_orders * price
                spend += row.spend
        return {
            "orders": orders,
            "gmv": gmv,
            "refunds": refunds,
            "returned": returned,
            "ad_gmv": ad_gmv,
            "spend": spend,
        }

    def query(self, name: str, days: int) -> dict:
        period = self.dates[-days:]
        previous = self.dates[-2 * days : -days]
        report = {
            "simulated": True,
            "currency": "CNY",
            "start": period[0].isoformat(),
            "end": period[-1].isoformat(),
            "days": days,
        }
        now = self.totals(period)
        if name in ("shop_overview", "shop_products"):
            report.update(previous_start=previous[0].isoformat(), previous_end=previous[-1].isoformat())
        if name == "shop_overview":
            old = self.totals(previous)["gmv"]
            delta = now["gmv"] - old
            report.update(
                orders=now["orders"],
                gmv=money(now["gmv"]),
                previous_gmv=money(old),
                gmv_delta=money(delta),
                change_pct=ratio(delta * 100, old),
                net_sales=money(now["gmv"] - now["returned"]),
            )
        elif name == "shop_sales_trend":
            rows = []
            for day in period:
                metrics = self.totals([day])
                rows.append(
                    {"date": day.isoformat(), "orders": metrics["orders"], "gmv": money(metrics["gmv"])}
                )
            report["rows"] = rows
        elif name in ("shop_products", "shop_inventory"):
            rows = []
            for sku, product in self.products.items():
                current = self.totals(period, sku)
                units = current["orders"]
                item = {"sku": sku, "name": product.name, "orders": units}
                if name == "shop_products":
                    prior = self.totals(previous, sku)["gmv"]
                    item.update(
                        gmv=money(current["gmv"]),
                        previous_gmv=money(prior),
                        gmv_delta=money(current["gmv"] - prior),
                    )
                else:
                    item.update(
                        stock=product.stock,
                        cover_days=ratio(product.stock * days, units),
                        shortage=product.stock * days < units * 7,
                    )
                rows.append(item)
            report["rows"] = rows
        elif name == "shop_refunds":
            report.update(
                orders=now["orders"],
                refunds=now["refunds"],
                refund_amount=money(now["returned"]),
                refund_pct=ratio(now["refunds"] * 100, now["orders"]),
            )
        elif name == "shop_ads":
            report.update(
                ad_gmv=money(now["ad_gmv"]),
                spend=money(now["spend"]),
                roas=ratio(now["ad_gmv"], now["spend"]),
            )
        else:
            raise ValueError("未知报表")
        return report

    def command(self, args: str) -> str:
        value = args.strip() or "7"
        if len(value) != 1 or value not in "1234567":
            return "用法：/shop [1-7]，例如 /shop 7"
        data = self.query("shop_overview", int(value))
        change = data["change_pct"]
        percent = f"{change}%" if change is not None else "无法计算"
        return (
            f"模拟店铺 · {data['start']} 至 {data['end']}\n"
            f"{data['orders']} 单，成交额 ¥{data['gmv']}，较上期 {percent}\n"
            f"扣除退款后 ¥{data['net_sales']}。输入 /shop-report 获取模型周报。"
        )

    def tool(self, name: str):
        async def execute(days: int = 7) -> list[dict]:
            data = self.query(name, validate({"days": days})["days"])
            return [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]

        return execute


REPORTS = {
    "shop_overview": "店铺订单数、成交额、扣退款销售额和上个等长周期的成交额变化率",
    "shop_sales_trend": "逐日订单数和成交额",
    "shop_products": "各商品订单数、成交额与上个等长周期的成交额增减",
    "shop_inventory": "期末库存、按日均订单估算的可售天数，shortage 表示不足未来七天需求",
    "shop_refunds": "按下单日统计全额退款订单、金额和退款率（百分比）",
    "shop_ads": "广告归因成交额、广告费及 ROAS（归因成交额除以广告费）",
}


def register(api: ExtensionAPI) -> None:
    shop = Shop()
    api.register_command("shop", shop.command)
    for name, description in REPORTS.items():
        api.register_tool(
            {
                "name": name,
                "description": f"模拟店铺，只读查询{description}。金额单位元，每单一件，分母为零时比率为 null。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "days": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 7,
                            "description": "截至快照最后一天的自然日数，默认 7 天",
                        }
                    },
                    "additionalProperties": False,
                },
            },
            shop.tool(name),
            validator=validate,
        )
