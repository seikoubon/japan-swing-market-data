"""Private JPX cash-market advisories. One bounded pass after evening publication."""

import csv
import gzip
import io
import json
import re
import time
import unicodedata
from datetime import date, datetime
from html import unescape
from zoneinfo import ZoneInfo

import httpx
import xlrd
from botocore.exceptions import ClientError

from .lake import canonical, digest, now
from .meter import get
from .vintage import create_checked

HOST = "https://www.jpx.co.jp"
ROOT = "paper-market/conditions"
EX = "/listing/others/ex-rights/"
BAND = "/equities/trading/domestic/06.html"
NEWS = "/news/static-archives-00.html"
HALT = "/markets/equities/suspended/"
RATIO = "/markets/equities/rights/index.html"
JST = ZoneInfo("Asia/Tokyo")


def require(x):
    if not x:
        raise ValueError("Unexpected or stale JPX disclosure")


def norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", unescape(re.sub(r"<[^>]*>", " ", s))))


def code(v):
    if isinstance(v, float):
        require(v.is_integer())
        v = str(int(v))
    require(re.fullmatch("[0-9A-Z]{4,5}", v))
    return v + "0" if len(v) == 4 else v


def ymd(s):
    return datetime.strptime(s, "%Y/%m/%d").date().isoformat()


def rights(raw, day):
    book = xlrd.open_workbook(file_contents=raw)
    try:
        sheet = book.sheet_by_index(0)
        require(sheet.ncols == 9 and sheet.name == day.replace("-", ""))
        require(ymd(sheet.cell_value(0, 0).removesuffix("公表分")) == day)
        window = re.findall(r"\d{4}/\d+/\d+", sheet.cell_value(1, 0))
        require(len(window) == 2 and ymd(window[0]) == day and ymd(window[1]) > day)
        require(
            list(map(norm, sheet.row_values(3)))
            == "基準日 (実質上)基準日 権利落日(普通取引) 権利落日(その他の取引) 銘柄コード 銘柄略称 市場 備考 更新フラグ".split()
        )

        def stamp(v):
            require(isinstance(v, float) and v.is_integer())
            return xlrd.xldate_as_datetime(v, book.datemode).date().isoformat()

        items = []
        for i in range(4, sheet.nrows):
            record, _, ex, _, k, _, _, kind, changed = sheet.row_values(i)
            require(len(str(k).split(".")[0]) == 5 and kind and changed in ("", "●"))
            items.append(
                dict(
                    code=code(k), record=stamp(record), effective=stamp(ex), kind=kind, changed=bool(changed)
                )
            )
        return dict(through=ymd(window[1]), rows=items)
    finally:
        book.release_resources()


def ratios(raw):
    out = {}
    for row in csv.reader(
        io.StringIO(raw.decode("utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "cp932"))
    ):
        require(len(row) == 6 and row[2].isdigit() and re.fullmatch(r"1:\d+(\.\d+)?", row[3]))
        require(code(row[1]) not in out and float(row[3][2:]) == float(row[4]) > 1)
        out[code(row[1])] = dict(lot=int(row[2]), ratio=row[4])
    return out


def limits(raw, day):
    reader = csv.reader(io.StringIO(raw.decode("cp932")))
    require(
        next(reader)
        == [
            "日付(date)",
            "銘柄コード(code)",
            "ストップ情報種別(type of closing price)",
            "ストップ配分連続日(consecutive business date)",
        ]
    )
    out = {}
    for stamp, k, kind, n in reader:
        require(ymd(stamp) == day and kind in {"1", "2", "3", "4"} and int(n) > 0 and code(k) not in out)
        out[code(k)] = [int(kind), int(n)]
    return out


def stops(html, day):
    today, history = html.split("本日の売買停止情報", 1)[1].split("過去の売買停止情報", 1)
    out = []
    for section, current in ((today, True), (history.split("</table>", 1)[0], False)):
        if current and "現在、該当する情報はありません。" in section:
            require("<td" not in section)
            continue
        require(all(k in norm(section) for k in ("売買停止時間", "売買再開時刻", "コード")))
        previous = []
        count = 0
        for line in re.findall(r"<tr\b[^>]*>(.*?)</tr>", section, re.S):
            cells = list(map(norm, re.findall(r"<td\b[^>]*>(.*?)</td>", line, re.S)))
            if not cells:
                continue
            if len(cells) == 2 and count:
                cells += previous[2:]
            require(len(cells) == 7)
            previous = cells
            count += 1
            d = ymd(cells[2])
            require(d <= day and (not current or d == day))
            if d == day or not re.fullmatch(r"\d{1,2}:\d\d", cells[5]):
                out.append(
                    dict(code=code(cells[1]), effective=d, start=cells[3], end=cells[4], resume=cells[5])
                )
        require(count or not current)
    return out


def notices(html, day, read):
    items = []
    dates = []
    for block in re.findall(r"<li\b[^>]*>(.*?)</li>", html, re.S):
        if "news-list-date" not in block or "news-list-title" not in block:
            continue
        d = ymd(re.search(r'news-list-date">(\d{4}/\d+/\d+)', block)[1])
        dates.append(d)
        if d != day or not re.search(
            "制限値幅|基準値段|売買停止|売買再開|上場廃止等の決定|売買単位|銘柄コードの変更", block
        ):
            continue
        link = re.search(r'href="(/news/\d+/\d{8}-[\w-]+\.html)"', block)[1]
        body = norm(read(link).decode())
        require(day.replace("-", "/") in body)
        hits = list(re.finditer(r"コード[:・]?([0-9A-Z]{4,5})(?![0-9A-Z])", body))
        require(hits)
        title = norm(block.split('news-list-title">', 1)[1].split("</span>", 1)[0])
        number = re.search(r"(\d+)銘柄", title)
        if number:
            require(len(hits) == int(number[1]))
        for i, m in enumerate(hits):
            section = body[m.end() : hits[i + 1].start() if i + 1 < len(hits) else len(body)]
            record = dict(code=code(m[1]), title=title, path=link, published_day=d)
            if "制限値幅" in title:
                value = re.search(
                    r"基準値段:([\d,.]+)円、ストップ高:([\d,.]+)円、ストップ安:([\d,.]+)円", section
                )
                effective = re.search(r"翌営業日\((\d+)月(\d+)日\)", body)
                if value and effective:
                    month = int(effective[1])
                    dt = date.fromisoformat(day)
                    record.update(effective=str(date(dt.year + (month < dt.month), month, int(effective[2]))))
                    ref, up, low = [float(x.replace(",", "")) for x in value.groups()]
                    require(up > ref > low > 0)
                    record.update(reference=ref, upper=up, lower=low)
            items.append(record)
    require(dates and max(dates) == day)
    return items


def collect(day, read):
    result = {}

    def capture(key, func):
        try:
            value = func()
            nonempty = value["rows"] if key == "rights" else value
            result[key] = dict(status="ok" if nonempty else "empty", data=value)
        except Exception as exc:
            result[key] = dict(status="failed", error=type(exc).__name__)

    def ex():
        links = re.findall(r'href="(/listing/others/ex-rights/[\w-]+/(\d{8})\.xls)"', read(EX).decode())
        require(links and max(k for _, k in links) == day.replace("-", ""))
        return rights(read(next(p for p, d in links if d == day.replace("-", ""))), day)

    def bands():
        html = read(BAND).decode()
        part = html.split("本日(1)または(2)のいずれかに該当した銘柄", 1)[1].split("</tr>", 1)[0]
        path = re.search(r'href="(/equities/trading/domestic/[\w-]+/(\d{4})\.csv)"', part)
        require(path and path[2] == day.replace("-", "")[4:])
        return limits(read(path[1]), day)

    capture("rights", ex)
    capture("limits", bands)
    capture("halts", lambda: stops(read(HALT).decode(), day))
    capture("news", lambda: notices(read(NEWS).decode(), day, read))

    def splits():
        rows = result["rights"]["data"]["rows"]
        dates = {r["record"] for r in rows if r["kind"] == "分割" and r["effective"] > day}
        if not dates:
            return {}
        links = re.findall(r"url:\s*'(/markets/equities/rights/[\w-]+/(\d{8})\.csv)'", read(RATIO).decode())
        require(links)
        return {d: ratios(read(p)) for p, stamp in links for d in dates if d.replace("-", "") == stamp}

    capture("ratios", splits)
    return result


def acquire(storage, run, client):
    day = run["end"]
    start = datetime.fromisoformat(run["started_at"]).astimezone(JST)
    if (
        run.get("expected_session") != day
        or start.date().isoformat() != day
        or not ("19:30" <= start.strftime("%H:%M") < "20:00")
    ):
        return
    pointer = json.loads(get(storage, "paper-market/evening/latest.json")[1])
    require(pointer["phase"] == "evening" and day == pointer["session"] == pointer["target"])
    snapshot = pointer["market_sha256"]
    require(digest(get(storage, "latest.json")[1]) == snapshot)
    key = f"{ROOT}/{day}/{snapshot}.json"
    try:
        prior = json.loads(get(storage, key)[1])
        require(prior["snapshot"] == snapshot and prior["day"] == day)
        return prior["complete"]
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in ("404", "NoSuchKey"):
            raise
    deadline = time.monotonic() + 65
    cache = {}
    sources = {}

    def read(path):
        if path in cache:
            return cache[path]
        require(
            re.fullmatch(r"/[a-z0-9][\w./-]*", path)
            and ".." not in path
            and len(sources) < 15
            and time.monotonic() < deadline
        )
        t = now()
        with client.stream("GET", HOST + path) as resp:
            require(resp.status_code == 200)
            data = bytearray()
            for part in resp.iter_bytes():
                data.extend(part)
                require(len(data) <= 4_000_000 and time.monotonic() < deadline)
            require(data)
            stamp = now()
            raw = bytes(data)
            packed = gzip.compress(raw, mtime=0)
            sha = digest(packed)
            create_checked(storage, "blobs/" + sha, packed)
            sources[path] = dict(
                url=HOST + path,
                started=t,
                received=stamp,
                saved=now(),
                sha256=digest(raw),
                blob=sha,
                published=resp.headers.get("last-modified"),
                bytes=len(raw),
                wire=len(packed),
            )
            cache[path] = raw
            return raw

    evidence = collect(day, read)
    complete = all(evidence[k]["status"] != "failed" for k in ("rights", "limits", "halts", "news"))
    result = dict(
        schema=1,
        day=day,
        snapshot=snapshot,
        projection=pointer["sha256"],
        started=run["started_at"],
        sources=sources,
        evidence=evidence,
        complete=complete,
        available=now(),
    )
    require(digest(get(storage, "latest.json")[1]) == snapshot)
    create_checked(storage, key, canonical(dict(result, sha256=digest(canonical(result)))))
    return complete


def morning_revision(storage, run):
    """Record a Friday comparison from files already materialized at 04:00. No JPX or vendor call."""
    from pathlib import Path

    import pyarrow.parquet as pq

    day = run["end"]
    if date.fromisoformat(day).weekday() != 4 or run["expected_session"] != day:
        return
    marker = json.loads(storage.marker.read_bytes())
    k = "clean/financials/" + day[:7] + ".parquet"
    path = Path(storage.root) / k
    if not path.is_file():
        return
    raw = path.read_bytes()
    require(digest(raw) == marker["files"][k])
    table = pq.read_table(
        io.BytesIO(raw),
        columns=["DiscNo", "DiscTime", "_row_hash"],
        filters=[("DiscDate", "=", date.fromisoformat(day))],
    )
    rows = {
        str(r["DiscNo"]): dict(published=day + "T" + r["DiscTime"] + "+09:00", hash=r["_row_hash"])
        for r in table.to_pylist()
    }
    require(len(rows) == table.num_rows)
    key = f"{ROOT}/{day}/first-morning.json"
    value = dict(day=day, snapshot=marker["snapshot"], source=digest(raw), rows=rows, observed=now())
    create_checked(storage, key, canonical(dict(value, sha256=digest(canonical(value)))))


def scheduled(storage, run):
    try:
        with httpx.Client(timeout=6, follow_redirects=False, trust_env=False) as client:
            return acquire(storage, run, client)
    except Exception:
        return False
