"""Transfer sealed buy orders and saved Rakuten RSS prices without opening Excel."""

import argparse
from contextlib import ExitStack
from datetime import date, datetime, time, timedelta
import math
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

import pandas as pd

from paper_live import DEMO_DAYS, HERE, JST, LEGS, OBS_FIELDS, STRATEGIES, book_lock
from core import csv, frame, read, sha
from openpyxl import load_workbook
from openpyxl.utils.datetime import from_excel

TEMPLATE = HERE / "source-cache/rakuten-rss-paper-template.xlsx"
ORDER_SHEET = "寄り引け損益"
OBS_SHEET = "ペーパー観測"
OBS_HEADER = ("戦略ID", "銘柄コード", "銘柄名", "株数", "RSS日付", "市場",
              "寄り価格", "寄り時刻", "引け価格", "引け時刻", "現在値フラグ")
SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
XML = "{" + SHEET_NS + "}"
ET.register_namespace("x", SHEET_NS)
ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")


def orders_for(day, keys, demo):
    book = HERE / ("demo" if demo else "desk")
    orders = {}
    folders = {}
    for key in keys:
        folder = book / key / day
        path = folder / ("plan.csv" if demo else "confirmed.csv")
        if not path.is_file():
            continue
        digest = sha(path)
        if not demo and digest != read(folder / "confirmation.json")["orders_sha"]:
            raise ValueError(f"{key} の確定注文が変更されています")
        for row in frame(path).to_dict("records"):
            code = str(row["code"])
            quantity = int(row["shares"])
            if (row["strategy"] != key or row["side"] != "buy" or not re.fullmatch(r"[A-Z0-9]{4,5}", code)
                    or quantity != row["shares"] or quantity <= 0 or quantity % 100):
                raise ValueError(f"{key} {code} の確定注文を確認してください")
            if (key, code) in orders:
                raise ValueError(f"{key} {code} の確定注文が重複しています")
            orders[key, code] = row
        if sha(path) != digest:
            raise ValueError(f"{key} の確定注文が取込中に変更されました")
        folders[key] = folder
    if not orders:
        raise ValueError(f"{day} の取込対象の{'デモ' if demo else '確定'}注文が0件です")
    return orders, folders


def write_values(raw, values):
    """Populate values in the authored template and preserve all native formulas."""
    root = ET.fromstring(raw)
    table = root.find(XML + "sheetData")
    rows = {int(row.attrib["r"]): row for row in table}
    for address, value in values.items():
        col, row_num = re.fullmatch(r"([A-Z]+)([0-9]+)", address).groups()
        row = rows[int(row_num)]
        cell = row.find(f"{XML}c[@r='{address}']")
        if cell is None:
            cell = ET.Element(XML + "c", {"r": address})
            for i, peer in enumerate(row):
                other = re.match("[A-Z]+", peer.attrib["r"])[0]
                if (len(other), other) > (len(col), col):
                    row.insert(i, cell)
                    break
            else:
                row.append(cell)
        if cell.find(XML + "f") is not None:
            raise ValueError(f"テンプレートの数式セル {address} は更新できません")
        for element in list(cell):
            cell.remove(element)
        if isinstance(value, int):
            cell.attrib.pop("t", None)
            ET.SubElement(cell, XML+"v").text = str(value)
        else:
            cell.set("t", "inlineStr")
            ET.SubElement(ET.SubElement(cell, XML+"is"), XML+"t").text = str(value)
    # Excel refreshes the formulas when opening and saving the daily copy.
    for cell in table.iter(XML+"c"):
        cached = cell.find(XML+"v")
        if cached is not None and cell.find(XML+"f") is not None:
            cell.remove(cached)
            cell.attrib.pop("t", None)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def refresh_on_open(raw):
    root = ET.fromstring(raw)
    calc = root.find(XML+"calcPr")
    if calc is None:
        calc = ET.SubElement(root, XML+"calcPr")
    calc.set("fullCalcOnLoad", "1")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def prepare(day, demo, orders, destination):
    if destination.exists():
        raise ValueError(f"観測値の上書きを防ぐため既存のExcelを使ってください {destination}")
    if len(orders) > 20:
        raise ValueError("この楽天RSSブックの20行を超えています。戦略を指定して分けてください")
    plan = {}
    watch = {"B2": day, "E2": "デモ専用" if demo else "ペーパー連携"}
    for i, ((key, code), order) in enumerate(orders.items(), 5):
        shares = int(order["shares"])
        name = order.get("company_name")
        plan.update({f"A{i}": code+".T", f"C{i}": shares, f"D{i}": "買い"})
        watch.update({f"A{i}": key, f"B{i}": code, f"C{i}": name if pd.notna(name) else "", f"D{i}": shares})
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    with ZipFile(TEMPLATE) as source, ZipFile(temporary, "w") as result:
        updates = {"xl/worksheets/sheet1.xml": plan, "xl/worksheets/sheet2.xml": {},
                   "xl/worksheets/sheet3.xml": watch}
        for entry in source.infolist():
            raw = source.read(entry)
            if entry.filename in updates:
                raw = write_values(raw, updates[entry.filename])
            elif entry.filename == "xl/workbook.xml":
                raw = refresh_on_open(raw)
            result.writestr(entry, raw)
    temporary.replace(destination)
    print(f"{len(orders)}件を転記しました {destination}")


def trading_date(value, epoch):
    if isinstance(value, (int, float)) and math.isfinite(value) and value >= 1:
        value = from_excel(value, epoch)
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        match = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", value.strip())
        if match:
            try:
                return date(*map(int, match.groups())).isoformat()
            except ValueError:
                return None
    return None


def quote_time(value):
    if isinstance(value, time):
        return value
    if isinstance(value, str):
        try:
            return time.fromisoformat(value.strip())
        except ValueError:
            return None
    if isinstance(value, (int, float)) and 0 <= value < 1:
        return (datetime.min + timedelta(seconds=round(value * 86_400))).time()
    return None


def quote_price(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        return value
    return None


def workbook_observations(path, day, demo, orders, now):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        source = book[ORDER_SHEET]
        sheet = book[OBS_SHEET]
        rows = list(sheet.iter_rows(min_row=4, max_row=24, min_col=1, max_col=11, values_only=True))
        order_rows = list(source.iter_rows(min_row=5, max_row=24, min_col=1, max_col=4, values_only=True))
        if rows[0] != OBS_HEADER or trading_date(sheet["B2"].value, book.epoch) != day:
            raise ValueError("Excelの項目または取引日が一致しません")
        if sheet["E2"].value != ("デモ専用" if demo else "ペーパー連携"):
            raise ValueError("Excelの用途が一致しません")
        close_enabled = source["B1"].value == "引け後" and now >= datetime.fromisoformat(day+"T15:30:00+09:00")
        known = {}
        seen = set()
        for row, main in zip(rows[1:], order_rows, strict=True):
            key, code, _, quantity, quoted_date, market, opening, opened, closing, closed, flag = row
            if key in (None, "") and code in (None, ""):
                continue
            identity = key, str(code)
            order = orders.get(identity)
            if (identity in seen or not order or quantity != order["shares"] or
                (main[0], main[2], main[3]) != (str(code)+".T", quantity, "買い")):
                raise ValueError(f"戦略ID・コード・株数が確定注文と一致しません {identity}")
            seen.add(identity)
            if trading_date(quoted_date, book.epoch) != day or market != "T":
                continue
            buy_price, sell_price = quote_price(opening), quote_price(closing)
            buy_time, sell_time = quote_time(opened), quote_time(closed)
            if buy_price and buy_time and time(9) <= buy_time < time(15,30):
                known[(*identity, "buy")] = (buy_time, buy_price, int(quantity), "楽天RSS東証・始値（ペーパー）")
            if (close_enabled and flag == "C" and sell_price and sell_time and
                time(15,30) <= sell_time and (not buy_time or sell_time > buy_time)):
                known[(*identity, "sell")] = (sell_time, sell_price, int(quantity), "楽天RSS東証・引け値（ペーパー）")
        if seen != set(orders):
            raise ValueError("Excelの銘柄が対象の確定注文と一致しません。出力時と同じ戦略を指定してください")
        return known
    finally:
        book.close()


def import_observations(day, folders, orders, quotes):
    pending = {}
    measured = 0
    for key, folder in folders.items():
        path = folder / "paper-observations.csv"
        data = pd.read_csv(path, dtype=str, keep_default_na=False)
        expected = {(code, leg) for strategy, code in orders if strategy == key for leg in LEGS}
        if (list(data.columns) != OBS_FIELDS or not data.strategy.eq(key).all() or
                not data.day.eq(day).all() or data.duplicated(["code","leg"]).any() or
                set(zip(data.code, data.leg)) != expected):
            raise ValueError(f"{key} の観測台帳が確定注文と一致しません")
        changed = False
        for i, row in data.iterrows():
            value = quotes.get((key, row["code"], row["leg"]))
            if value is None or row["status"] != "未計測":
                continue
            if any(row[field] for field in OBS_FIELDS[5:]):
                raise ValueError(f"{key} {row['code']} に未確定の入力があります")
            observed, price, shares, source = value
            stamp = datetime.combine(date.fromisoformat(day), observed, tzinfo=JST).isoformat()
            data.loc[i, OBS_FIELDS[4:]] = ["約定", stamp, str(price), str(shares), source]
            changed = True
        if changed:
            for _, pair in data.groupby("code"):
                times = pair.set_index("leg").observed_at_jst
                if times["buy"] and times["sell"] and datetime.fromisoformat(times["buy"]) >= datetime.fromisoformat(times["sell"]):
                    raise ValueError(f"{key} の寄り・引けの観測時刻の順序が不正です")
            pending[path] = data
        measured += int(data.status.eq("約定").sum())
    for path, data in pending.items():
        temporary = path.with_suffix(".tmp")
        csv(data, temporary)
        temporary.replace(path)
        print(f"{path.parent.parent.name} 保存済み {int(data.status.eq('約定').sum())}側 / {len(data)}側 {path}")
    print(f"RSSで照合できた {len(quotes)}側。台帳の保存済み約定は合計 {measured}側。")


def main():
    parser = argparse.ArgumentParser(description="Rakuten RSS paper observations")
    parser.add_argument("action", choices=("rss-prepare", "rss-import"))
    parser.add_argument("--day", type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--strategy", nargs="+", choices=STRATEGIES, default=STRATEGIES)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    now = datetime.now(JST)
    day = args.day or (DEMO_DAYS["JG04"] if args.demo else now.date().isoformat())
    folder = HERE / ("demo" if args.demo else "rss") / day
    path = args.workbook or folder / "rakuten-rss-paper.xlsx"
    try:
        with ExitStack() as locks:
            root = HERE / ("demo" if args.demo else "desk")
            for key in sorted(set(args.strategy)):
                locks.enter_context(book_lock(root / key))
            orders, folders = orders_for(day, args.strategy, args.demo)
            if args.action == "rss-prepare":
                prepare(day, args.demo, orders, path)
            else:
                observations = workbook_observations(path, day, args.demo, orders, now)
                import_observations(day, folders, orders, observations)
    except (BadZipFile, KeyError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
