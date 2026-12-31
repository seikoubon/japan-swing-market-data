"""JPX delisting decisions for Alpha. Preserve the original research CSV and sealed plans."""
import csv
import html
import json
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "paper_runtime/practical-trading-methods-followup-20261201/dated-decisions.csv"
SEED = ROOT / "paper_runtime/six-quant-20261213/alpha-notices.json"
INDEX = "/news/static-archives-00.html"
JPX = "https://www.jpx.co.jp"
JST = timezone(timedelta(hours=9))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def fetch(path):
    import os
    if path==INDEX and os.getenv("PAPER_JPX_INDEX"):
        return Path(os.environ["PAPER_JPX_INDEX"]).read_text(encoding="utf8")
    if not re.fullmatch(r"/news/(?:static-archives-\d+|\d{4}/\d{8}-\d+)\.html", path):
        raise ValueError("JPX notice path")
    with build_opener(NoRedirect).open(Request(JPX + path), timeout=9) as response:
        raw = response.read(2_000_001)
        if response.status != 200 or len(raw) > 2_000_000:
            raise ValueError("JPX notice response")
    return raw.decode("utf8")


def clean(value):
    return unicodedata.normalize("NFKC", html.unescape(re.sub("<[^>]+>", "", value))).strip()


def codes(page, day):
    if day.replace("-", "/") not in page:
        raise ValueError("JPX notice date mismatch")
    found = set()
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", page, re.S | re.I):
        cells = [clean(v) for v in re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", row, re.S | re.I)]
        if not cells:
            continue
        if "銘柄" in cells[0] and not any(k in cells[0] for k in ("日", "期間", "理由")):
            found.update(re.findall(r"コード\s*:\s*([0-9][0-9A-Z]{3})(?![0-9A-Z])", " ".join(cells)))
        if len(cells) >= 3 and re.fullmatch("[0-9][0-9A-Z]{3}", cells[1]):
            found.add(cells[1])
    if not found:
        raise ValueError("JPX security code missing")
    return sorted(found)


def refresh(previous, decision, read=fetch, clock=lambda: datetime.now(JST)):
    """Read the official monthly index once per new decision. Fetch only unseen notices."""
    if previous["through"] >= decision:
        return previous
    first = date.fromisoformat(previous["through"]) + timedelta(days=1)
    last = date.fromisoformat(decision)
    landing = read(INDEX)
    routes = {f"{int(y):04}-{int(m):02}": path
              for path, y, m in re.findall(
                  r'<option value="([^"]+)"[^>]*>\s*(\d{4})年(\d+)月</option>', landing)}
    months = sorted({(first + timedelta(days=i)).isoformat()[:7] for i in range((last-first).days+1)})
    notices = dict(previous["notices"])
    for month in months:
        route = routes.get(month)
        if not route:
            raise ValueError("JPX archive month unavailable")
        page = landing if route == INDEX else read(route)
        dates = re.findall(r'news-list-date">(\d{4}/\d+/\d+)', page)
        if not dates or not all(d.replace("/", "-")[:7] == month for d in dates):
            raise ValueError("JPX index format changed")
        if month == decision[:7] and max(dates).replace("/", "-") < decision:
            raise ValueError("JPX index has not reached the decision day")
        links = re.findall(r'<a\s+href="([^"]+)"[^>]*>(.*?)</a>', page, re.S)
        if sum('news-list-date">' in body for _, body in links) != len(dates):
            raise ValueError("Incomplete JPX index")
        for path, body in links:
            day = re.search(r'news-list-date">(\d{4}/\d+/\d+)', body)
            if not day:
                continue
            day = day[1].replace("/", "-")
            if day > decision or day <= "2026-12-01":
                continue
            title = re.search(r'news-list-title">([^<]+)', body)
            if not title:
                raise ValueError("Missing JPX headline")
            title = clean(title[1])
            if ("上場廃止" not in title or not any(w in title for w in ("決定", "取消", "変更", "取り消"))
                    or any(w in title for w in ("デリバティブ", "猶予期間", "社債", "可能性について"))):
                continue
            if path not in notices:
                action = "cancel" if re.search(r"(決定|廃止|指定).{0,4}(取消|取り消)", title) else "restrict"
                found = codes(read(path), day)
                notices[path] = dict(published=day, action=action, codes=found,
                                     observed_at=clock().astimezone(JST).isoformat(timespec="seconds"))
    stamp = clock().astimezone(JST)
    if stamp.date() < last:
        raise ValueError("Future JPX coverage")
    return dict(through=decision, checked_at=stamp.isoformat(timespec="seconds"), notices=notices)


def exclusions(decision, snapshot, cutoff):
    if snapshot["through"] < decision:
        raise ValueError("JPX notice coverage unavailable")
    with HISTORY.open(encoding="utf-8-sig") as f:
        rows = [(r["published"], r["code"], r["action"]) for r in csv.DictReader(f)]
    for row in snapshot["notices"].values():
        if datetime.fromisoformat(row["observed_at"]) <= cutoff:
            rows.extend((row["published"], c, row["action"]) for c in row["codes"])
    blocked = set()
    for day, code, action in sorted(rows, key=lambda item: item[0]):
        if day <= decision:
            (blocked.add if action == "restrict" else blocked.discard)(code + "0")
    return blocked


def load_seed():
    return json.loads(SEED.read_bytes())
