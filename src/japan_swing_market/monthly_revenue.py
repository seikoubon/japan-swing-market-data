"""Collect monthly observations inside the existing market job. No ledger access."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from urllib.parse import urlencode
from urllib.request import urlopen

import boto3
from botocore.exceptions import ClientError

JST = timezone(timedelta(hours=9))
PREFIX = "paper-inputs/tw-revenue-v1"
URLS = {
    "TWSE": "https://openapi.twse.com.tw/v1/opendata/t187ap05_L",
    "TPEX": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O",
}
CALENDAR = "https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK?response=json&date="
FINMIND = "https://api.finmindtrade.com/api/v4/data?"


def get_json(store, bucket, key):
    try:
        obj = store.get_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return None, None
        raise
    with obj["Body"] as stream:
        return json.load(stream), obj["ETag"]


def fetch(store, bucket, month, name, url):
    with urlopen(url, timeout=12) as stream:
        raw = stream.read()
    at = datetime.now(JST).isoformat()
    key = f"{PREFIX}/{month}/{at.replace(':','')}-{name}-{sha256(raw).hexdigest()}.json"
    store.put_object(Bucket=bucket, Key=key, Body=raw, IfNoneMatch="*",
                     Metadata={"received": at, "source": name})
    return json.loads(raw), dict(source=name, received=at, raw=key)


def first_session(data, start):
    # Actual trades also capture unplanned typhoon closures.
    prefix = f"{start.year-1911:03}/{start.month:02}/"
    if data.get("stat") != "OK":
        return None
    return min((start.replace(day=int(r[0][-2:])) for r in data["data"]
                if r[0].startswith(prefix) and int(r[0][-2:]) >= 10), default=None)


def official(rows, month, codes, evidence):
    y, m = map(int, month.split("-"))
    expected = f"{y-1911:03}{m:02}"
    found = {}
    for row in rows:
        code = str(row.get("公司代號", ""))
        if code not in codes or str(row.get("資料年月")) != expected:
            continue
        try:
            value = int(str(row["營業收入-當月營收"]).replace(",", "")) * 1000
        except (ValueError, KeyError):
            continue
        if code in found and found[code]["value"] != value:
            raise ValueError("Ambiguous revenue")
        found[code] = dict(evidence, value=value, source_day=row.get("出表日期"))
    return found


def supplement(fetch_one, month, code):
    url = FINMIND + urlencode(dict(dataset="TaiwanStockMonthRevenue", data_id=code,
                                  start_date=month+"-01"))
    rows, meta = fetch_one("FinMind-"+code, url)
    values = [r for r in rows["data"] if str(r["stock_id"]) == code and
              f"{int(r['revenue_year']):04}-{int(r['revenue_month']):02}" == month]
    if len(values) == 1:
        return dict(meta, value=int(values[0]["revenue"]), listed=values[0].get("create_time"))


def collect(store, bucket, start, codes, now, getter=fetch):
    month = str(start-timedelta(days=1))[:7]
    key = f"{PREFIX}/{month}/observations.json"
    state, etag = get_json(store, bucket, key)
    if state and state.get("complete"):
        return
    def grab(name, url):
        return getter(store, bucket, month, name, url)
    if not state:
        sessions, calendar = grab("FMTQIK", CALENDAR+start.strftime("%Y%m01"))
        due = first_session(sessions, start)
        if not due or now.date() < due or (now.date() == due and now.hour < 19):
            return
        state = dict(month=month, due=str(due), calendar=calendar, attempts=[], values={})
    due = date.fromisoformat(state["due"])
    morning = due + timedelta(days=1)
    slot = ("evening" if now.date() == due else
            "morning" if now.date() == morning and now.hour < 12 else "late")
    if any(a["day"] == str(now.date()) and a["hour"] == now.hour for a in state["attempts"]):
        return
    trace = dict(day=str(now.date()), hour=now.hour, slot=slot, sources=[], errors=[])
    values = state["values"]
    for name, url in URLS.items():
        try:
            rows, evidence = grab(name, url)
            trace["sources"].append(evidence)
            for code, obs in official(rows, month, codes, evidence).items():
                values.setdefault(code, obs)
        except Exception as exc:
            trace["errors"].append([name, type(exc).__name__])
    trace["official_missing"] = sorted(codes-values.keys())
    if slot != "evening" and trace["official_missing"]:
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {c: pool.submit(supplement, grab, month, c) for c in trace["official_missing"]}
            for code, job in jobs.items():
                try:
                    obs = job.result()
                    if obs:
                        values[code] = obs
                except Exception as exc:
                    trace["errors"].append([code, type(exc).__name__])
    trace["missing"] = sorted(codes-values.keys())
    state["attempts"].append(trace)
    state["complete"] = not trace["missing"]
    if state["complete"]:
        state["completed"] = max(v["received"] for v in values.values())
        state["slot"] = slot
    condition = {"IfMatch": etag} if etag else {"IfNoneMatch": "*"}
    store.put_object(Bucket=bucket, Key=key, Body=json.dumps(state).encode(),
                     ContentType="application/json", **condition)
    if trace["errors"] or trace["missing"]:
        print("::warning::Monthly observations incomplete or alternate source required")


def main():
    now = datetime.now(JST)
    if now.date() < date(2027, 1, 10):
        return
    store = boto3.client("s3", region_name="auto", endpoint_url=os.environ["SWING_S3_ENDPOINT"])
    bucket = os.environ["SWING_S3_BUCKET"]
    config, _ = get_json(store, bucket, PREFIX+"/scope.json")
    codes = set(config["codes"])
    if not codes or not all(c.isdigit() and len(c) == 4 for c in codes):
        raise ValueError("Missing coverage")
    start = date(2027, 1, 1)
    while start.replace(day=10) <= now.date():
        if now.date() > start.replace(day=10) or now.hour >= 19:
            try:
                collect(store, bucket, start, codes, now)
            except Exception as exc:
                print(f"::warning::Monthly input unavailable ({type(exc).__name__})")
        start = (start+timedelta(days=32)).replace(day=1)
