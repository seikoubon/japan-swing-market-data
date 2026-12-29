"""Daily realized amounts and audit labels for export only. Never change the books."""
from collections import defaultdict
from decimal import Decimal
from math import fsum, isfinite

# Recorded delays, not hypothetical trades. Preserve the actual exit date and price.
DELAYED = {
    "P10_night_cash_overnight": ("4082",),
    "normal_momentum_overnight": ("6227",),
    "P05_ibs_market10": ("4564", "6770"),
}
MISSING = ("朝の記録なし", "前夜の確定なし", "寄り前予定なし", "前夜計画なし")


def realized_on_sales(fills):
    """An empty completed order list realizes zero. An unpriced sale does not."""
    values = [f.get("pnl") for f in fills if f["side"] == "sell"]
    if any(v is None or not isfinite(v) for v in values):
        return None
    return fsum(values)


def note(row, text):
    prior = row.get("notice") or ""
    if text not in prior:
        row["notice"] = " ".join(filter(None, [prior, text]))


def annotate_results(records):
    totals = defaultdict(Decimal)
    seen = set()
    delayed = set()
    for row in sorted(records, key=lambda r: r["day"]):
        name, day, status = row["account"], row["day"], row["status"]
        if (name, day) in seen:
            raise ValueError(f"Duplicate journal account/day: {name} {day}")
        seen.add((name, day))
        row["cumulative_realized"] = None
        pair_only = status == "ペーパー売買" and row.get("nav") is None
        if "開始前" in status or (row.get("nav") is None and not pair_only):
            row["realized"] = None
            row["decision_basis"] = "開始前" if "開始前" in status else "未確定"
            continue
        trades = row.get("trades", [])
        settled = any(t.get("pnl") is not None for t in trades)
        if pair_only:
            row["decision_basis"] = "売買記録のみ"
        elif "事後補算" in status or "事後補算" in (row.get("notice") or ""):
            row["decision_basis"] = "事後補算（参考値）"
            row["status"] = status if "事後補算" in status else "事後補算（参考値）"
        elif any(key in status or key in (row.get("notice") or "") for key in MISSING):
            row["decision_basis"] = "欠測"
            if "欠測" not in status:
                row["status"] = "欠測・" + status
            note(row, "事前判定の記録欠落。候補ゼロとして集計しません。"
                 + ("既存建玉の記録済み決済は日計に含めます。" if settled else ""))
            if not settled:
                row["realized"] = None
            if day == "2026-12-10" and name in DELAYED:
                delayed.update((name, c) for c in DELAYED[name])
                note(row, "決済延期 " + "・".join(DELAYED[name]) + "。実際の台帳を維持しています。")
        elif "要確認" in status:
            row["decision_basis"] = "要確認"
        else:
            row["decision_basis"] = "事前判定"
        for trade in trades:
            code = str(trade.get("code", ""))[:4]
            if (name, code) in delayed and trade["side"] == "sell" and trade.get("exit") is not None:
                note(row, f"{code} は2026年12月10日から決済を繰り越しました。")
                delayed.remove((name, code))
        # A sale without proceeds/P&L must never become a zero-profit day.
        if not pair_only and any(t.get("exit") is not None and t.get("pnl") is None for t in trades):
            row["realized"] = None
        if row.get("realized") is None:
            if row["decision_basis"] != "欠測":
                note(row, "当日の確定損益は未確定です。")
            continue
        totals[name] += Decimal(str(row["realized"]))
        amount = totals[name]
        row["cumulative_realized"] = int(amount) if amount == int(amount) else float(amount)
        # The existing MCP reader exposes the notice, while the site sums the daily field.
        if "累積実現" not in (row.get("notice") or ""):
            note(row, f"累積確定損益（記録済み分） {amount:+,.0f}円。")
