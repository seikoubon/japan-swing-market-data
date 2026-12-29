"""決済組数による評価を行わず、日々のペーパー売買のみを日誌に載せる。"""
import json

from scripts.paper_buyback_end import NAME, ETF


def append_buyback(root, records, make_record, trade):
    book = root/"output/paper-buyback-end"
    fees_file = book/"fees.json"
    fees = json.loads(fees_file.read_bytes()) if fees_file.exists() else {}
    days = sorted(path.parent.name for path in book.glob("20??-??-??/closing.json"))
    for path in sorted(book.glob("20??-??-??/closing.json")):
        state = json.loads(path.read_bytes())
        trades = []
        for key in ("opened", "closed"):
            for p in state[key]:
                closing = key == "closed"
                label = "組決済" if closing else "組開始"
                reason = f"{p['pair']}　{label}。証券会社の売建可否は未確認。"
                if closing:
                    charged = fees.get(p["pair"], {})
                    period = [d for d in days if p["entry_day"] <= d < p["exit_day"]]
                    known = sum(charged[d]["yen"] for d in period if d in charged)
                    reason += f" 逆日歩記録済み {known:,.2f}円、未記録 {sum(d not in charged for d in period)}営業日。"
                trades.append(trade(p["code"], "buy" if closing else "sell",
                                    "理論買戻し" if closing else "理論売建て", p["qty"], p["entry"],
                                    p.get("exit"), p.get("price_pnl"), reason, NAME))
                trades.append(trade(ETF, "sell" if closing else "buy", "1306ヘッジ理論約定",
                                    p["etf_qty"], p["etf_entry"], p.get("etf_exit"), reason=reason, strategy=NAME))
        if trades:
            records.append(make_record(state["day"], NAME, "ペーパー売買", len(trades), len(trades),
                                       trades=trades, realized=sum(p["price_pnl"] for p in state["closed"]),
                                       notice="個別株売りと1306買いの決済価格差を組ごとに一度だけ集計。逆日歩・執行コストは含みません。"))
    return [dict(id=NAME, group="その他スイング", stopped=None)]
