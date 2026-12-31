"""Read the existing JG04 desk's time-sealed instructions for the shared comparison."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import io
import json
import math
from pathlib import Path

from paper_drafts import confirmation_window, load_draft
from research_workspace import temporary_duckdb


ROOT = Path(__file__).resolve().parents[1]
DESK = ROOT / "paper_runtime/paper-holdout-20261120"
PRICES = ROOT.parent / "japan-swing-trading/data/clean/prices"


def load(path):
    return json.loads(path.read_bytes())


def checked_csv(path, digest):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"JG04の確定済みファイルに相違 {path.name}")
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))


def prepare(rows):
    orders = []
    for r in rows:
        if (r["strategy"], r["side"], r["plan_status"]) != ("JG04", "buy", "submit"):
            raise ValueError("JG04の元注文の種別が一致しません")
        q = int(r["shares"])
        bound = float(r["max_open_yen"])
        if q <= 0 or q % 100 or not (math.isfinite(bound) and bound > 0):
            raise ValueError("JG04の確定株数または上限価格が不正です")
        orders.append(dict(code=str(r["code"]), company=r.get("company_name") or "", rank=int(r["rank"]),
                           shares=q, max_open_yen=bound))
    if len(orders) > 5 or len({r["code"] for r in orders}) != len(orders):
        raise ValueError("JG04の候補一覧に相違があります")
    return sorted(orders, key=lambda r: (r["rank"], r["code"]))


def evidence(draft, day, decision):
    cutoff = draft["inputs"]["cutoff_date"]
    if ((draft["case"], draft["day"], draft["decision"], draft["roundtrip_bp"]) != ("JG04", day, decision, 0)
            or not cutoff < decision < day):
        raise ValueError("JG04の取引日・決定日・開示期限に相違があります")
    return cutoff


def evening(decision, day):
    path = DESK / "overnight/JG04" / day / "candidate.json"
    if not path.is_file():
        return dict(status="conditional", decision=decision, day=day, rows=[],
                    note="JG04の前夜候補が未保存。寄り前に現行台帳で確定された注文のみ対象。")
    raw = load(path)
    result = load_draft(path, raw["key"])
    if result is None:
        raise ValueError("JG04の前夜候補の保存ハッシュに相違があります")
    draft = result["draft"]
    cutoff = evidence(draft, day, decision)
    at = datetime.fromisoformat(draft["saved_jst"])
    if at.utcoffset() != timedelta(hours=9) or not (decision <= at.date().isoformat() < day):
        raise ValueError("JG04の候補は前夜に保存されていません")
    for name, digest in result["evidence"].items():
        if Path(name).name != name or sha256((path.parent / name).read_bytes()).hexdigest() != digest:
            raise ValueError("JG04の前夜候補の開示証跡に相違があります")
    return dict(status="fixed", day=day, decision=decision, rows=prepare(result["orders"]), filed=draft["saved_jst"],
                cutoff=cutoff, source_sha=raw["sha256"], note=f'JG04開示期限 {cutoff}。{draft["candidate_status"]}。前夜保存済み。')


def morning(day, evening_result):
    if evening_result["day"] != day:
        raise ValueError("JG04の対象日が一致しません")
    folder = DESK / "desk/JG04" / day
    if not (folder / "confirmation.json").is_file() and (folder / "closing.json").is_file():
        reference = load(folder / "closing.json").get("reconstruction")
        if reference:
            evidence(reference["draft"], day, evening_result["decision"])
            orders = prepare(checked_csv(folder / "reference-orders.csv", reference["orders_sha"]))
            return dict(status="reconstructed", day=day, decision=evening_result["decision"], rows=orders,
                        filed=reference["saved_jst"], orders_sha=reference["orders_sha"], note=reference["note"])
    if not (folder / "confirmation.json").is_file():
        return dict(status="pending", day=day, rows=[], note="JG04の当日寄り前確定台帳の保存待ち。")
    seal, draft = load(folder / "confirmation.json"), load(folder / "morning.json")
    evidence(draft, day, evening_result["decision"])
    at = datetime.fromisoformat(seal["saved_jst"])
    if ((seal["case"], seal["day"]) != ("JG04", day) or at.utcoffset() != timedelta(hours=9)
            or not (confirmation_window(day, at) or confirmation_window(day, at, overnight=True, decision=evening_result["decision"]))
            or seal["orders_sha"] != draft["plan_sha"]):
        raise ValueError("JG04の寄り前確定を検証できません")
    orders = prepare(checked_csv(folder / "confirmed.csv", seal["orders_sha"]))
    if len(orders) != seal["orders"] or (evening_result["status"] == "fixed" and orders != evening_result["rows"]):
        raise ValueError("JG04の夜間と寄り前の確定注文が一致しません")
    return dict(status="confirmed", day=day, decision=evening_result["decision"], rows=orders,
                filed=seal["saved_jst"], orders_sha=seal["orders_sha"], note="JG04の寄り前確定台帳と照合済み。")


def settled(day, morning_result):
    if morning_result.get("day") != day or morning_result["status"] not in ("confirmed", "reconstructed"):
        raise ValueError("JG04の寄り前確定記録が必要です")
    folder = DESK / "desk/JG04" / day
    close = load(folder / "closing.json")
    if ((close["case"], close["day"], close["decision"]) != ("JG04", day, morning_result["decision"])
            or close["confirmed_sha"] != morning_result["orders_sha"]):
        raise ValueError("JG04の朝注文と締め台帳の対応を確認できません")
    fills = checked_csv(folder / "fills.csv", close["fills_sha"])
    orders = morning_result["rows"]
    if [(r["code"], int(r["shares"])) for r in fills] != [(r["code"], r["shares"]) for r in orders]:
        raise ValueError("JG04の日次約定台帳の銘柄または株数に相違があります")
    if not orders:
        return []
    with temporary_duckdb(threads=1, memory_limit="128MB") as db:
        raw = db.execute("""SELECT Code, Vo FROM read_parquet(?) WHERE Date=?::DATE
                            AND Code IN (SELECT unnest(?))""",
                         [str(PRICES / f"{day[:7]}.parquet"), day, [r["code"] for r in orders]]).fetchall()
    volume = dict(raw)
    if len(raw) != len(orders) or set(volume) != {r["code"] for r in orders}:
        raise ValueError("JG04の日足出来高の欠落または重複があります")
    result = []
    for order, fill in zip(orders, fills, strict=True):
        bought = int(fill["filled"])
        opening = float(fill["official_open_yen"]) if fill["official_open_yen"] else None
        closing = float(fill["official_close_yen"]) if fill["official_close_yen"] else None
        qty = volume[order["code"]]
        if bought and not all(x is not None and math.isfinite(x) and x > 0 for x in (opening, closing, qty)):
            raise ValueError("JG04のモデル成立に必要な日足が不足しています")
        result.append(dict(**order, filled=bought, opening=opening, closing=closing, volume=qty,
                           execution_note=fill["execution_note"]))
    return result
