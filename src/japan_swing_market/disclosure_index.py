"""Capture public disclosure metadata in a separate private R2 prefix."""
import csv
from datetime import date, datetime, timedelta
from io import StringIO
import json
import os
import re
import unicodedata
from urllib.parse import urljoin
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import boto3
from botocore.exceptions import ClientError

JST = ZoneInfo("Asia/Tokyo")
PREFIX = "paper-inputs/disclosure-index/v1"
LIMIT = 6000


def get(url):
    with urlopen(url, timeout=20) as stream:
        return stream.read()


def index_rows(first, last):
    url = f"https://webapi.yanoshin.jp/webapi/tdnet/list/{first:%Y%m%d}-{last:%Y%m%d}.json?limit={LIMIT}"
    response = json.loads(get(url))
    items = response["items"]
    if not isinstance(items, list) or int(response["total_count"]) < len(items):
        raise ValueError("Invalid index response")
    if len(items) >= LIMIT or int(response["total_count"]) > len(items):
        if first == last:
            raise ValueError("Daily index truncated")
        middle = first + (last-first)//2
        return index_rows(first, middle) + index_rows(middle+timedelta(days=1), last)
    found = []
    for item in items:
        doc = item["Tdnet"]
        stamp = datetime.fromisoformat(doc["pubdate"])
        if not first <= stamp.date() <= last:
            raise ValueError("Date outside request")
        title = "".join(unicodedata.normalize("NFKC", doc["title"]).split())
        if ("自己株式" in title or "自己の株式" in title) and "取得" in title:
            found.append(dict(id=str(doc["id"]), code=str(doc["company_code"]), title=doc["title"],
                              publication=stamp.isoformat(), update_history=doc.get("update_history")))
    return found


def regulations(day):
    flags = {"jpx": None, "jsf": None}
    try:
        base = "https://www.jpx.co.jp/markets/equities/ss-reg/"
        html = get(base).decode("utf-8")
        link = re.search(r'href="([^"]*/' + day.strftime("%Y%m%d") + r'_Stocks_Restricted_Nextday\.csv)"', html)
        if link:
            raw = get(urljoin(base, link[1])).decode("cp932")
            rows = [r for r in csv.reader(StringIO(raw)) if r and any(r)]
            if all(len(r) >= 2 and re.fullmatch(r"[0-9A-Z]{4}", r[0]) for r in rows):
                flags["jpx"] = [r[0]+"0" for r in rows]
    except (OSError, UnicodeError, ValueError, csv.Error):
        pass
    try:
        raw = get("https://www.taisyaku.jp/data/seigenichiran.csv").decode("cp932")
        lines = raw.splitlines()
        header = next(i for i, line in enumerate(lines) if "銘柄コード" in line and "実施措置" in line)
        flags["jsf"] = [dict(code=r["銘柄コード"]+"0", measure=r["実施措置"], detail=r["実施内容"],
                             effective=date.fromisoformat(r["通知日・実施日"].replace("/", "-")).isoformat())
                        for r in csv.DictReader(line for line in lines[header:] if line.strip())
                        if re.fullmatch(r"[0-9A-Z]{4}", r.get("銘柄コード") or "")]
    except (KeyError, OSError, StopIteration, UnicodeError, ValueError, csv.Error):
        pass
    return flags


def previous(s3, bucket, day):
    keys = [f"{PREFIX}/{day-timedelta(days=days)}/evening.json" for days in range(1, 5)]
    if 0 < (day-date(2026, 12, 11)).days <= 4:
        keys.append(f"{PREFIX}/bootstrap/2026-12-11.json")
    for key in keys:
        try:
            obj = s3.get_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
                continue
            raise
        with obj["Body"] as stream:
            data = json.load(stream)
        if data["status"] == "ok":
            return data
    return None


def reverse_fees():
    try:
        lines = get("https://www.taisyaku.jp/data/shina.csv").decode("cp932").splitlines()
        header = next(i for i, line in enumerate(lines) if line.startswith("貸借申込日,決済日,コード,"))
        values = {}
        for row in csv.DictReader(line for line in lines[header:] if line.strip()):
            if row["取引所区分"] != "東証":
                continue
            d = datetime.strptime(row["貸借申込日"], "%Y%m%d").date().isoformat()
            raw = row["当日品貸料率（円）"]
            rate = float(raw) if re.fullmatch(r"\d+(?:\.\d+)?", raw) else (0 if row["備考"] == "満額" else None)
            values.setdefault(d, {})[row["コード"]+"0"] = rate
        return values
    except (KeyError, OSError, StopIteration, ValueError, UnicodeError, csv.Error):
        return {}


def capture(day, prior):
    start = day - timedelta(days=90)
    refresh = start if prior is None else max(start, date.fromisoformat(prior["day"])-timedelta(days=3))
    saved = {row["id"]: row for row in (prior or {}).get("rows", [])
             if str(start) <= row["publication"][:10] < str(refresh)}
    while refresh <= day:
        end = min(day, refresh+timedelta(days=6))
        for row in index_rows(refresh, end):
            saved[row["id"]] = row
        refresh = end + timedelta(days=1)
    return list(saved.values())


def main():
    now = datetime.now(JST)
    phase = "morning" if now.hour < 12 else "evening"
    day = now.date()
    bucket = os.environ["SWING_S3_BUCKET"]
    s3 = boto3.client("s3", region_name="auto", endpoint_url=os.environ["SWING_S3_ENDPOINT"])
    data = dict(day=str(day), phase=phase, status="failed")
    try:
        data["rows"] = capture(day, previous(s3, bucket, day))
        data.update(status="ok", received=datetime.now(JST).isoformat())
    except Exception as exc:
        data["error"] = type(exc).__name__
    if phase == "evening" and data["status"] == "ok":
        data["flags"] = regulations(day)
    data["reverse_fees"] = reverse_fees()
    key = f"{PREFIX}/{day}/{phase}.json"
    try:
        s3.put_object(Bucket=bucket, Key=key, Body=json.dumps(data, ensure_ascii=False).encode(),
                      ContentType="application/json", IfNoneMatch="*")
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in ("PreconditionFailed", "412"):
            raise
    print("Disclosure index snapshot processed" if data["status"] == "ok" else "Disclosure index fetch failed")


if __name__ == "__main__":
    try:
        main()
    finally:
        try:
            from monthly_revenue import main as monthly_revenue
            monthly_revenue()
        except Exception as exc:
            print(f"::warning::Monthly input unavailable ({type(exc).__name__})")
