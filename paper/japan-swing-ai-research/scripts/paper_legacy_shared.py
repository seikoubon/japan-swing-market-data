"""Prospective account for the original P10 + JG04 shared-cash replay."""
import argparse
import json

from paper_rotation import ROOT, START, CAPITAL, daily, read, seal, source_receipt
from paper_drafts import REFERENCE_START, confirmation_window, reconstruction, tomorrow

BOOK = ROOT / "output/paper-legacy-shared"
ACCOUNT = "旧P10＋JG04共用"
DESCRIPTION = ("JG04の寄り買付を優先し、P10は月末の上位10銘柄から引け買付。"
               "共用10枠、初期現金500万円。JG04に注文した銘柄と枠を同日のP10から除外。"
               "寄り売却・JG04の引け売却の代金は受渡まで再利用しません。")


def run(phase, clock, calendar):
    import paper_legacy_shared_engine as engine
    import paper_legacy_shared_jg as jg

    now = clock()
    today = now.date().isoformat()
    if phase in ("morning", "overnight"):
        overnight = phase == "overnight"
        from paper_drafts import EARLY,next_session
        early=EARLY and overnight and today in calendar and now.hour==20
        day = next_session(today,calendar) if early else tomorrow(today, calendar) if overnight else today
        if day is None:
            return dict(status="market_closed")
        path = BOOK / day
        if day < START or (path / "morning.json").exists():
            return dict(status="already_complete")
        if day not in calendar or not confirmation_window(day, now, overnight=overnight,decision=today if early else None):
            return dict(status="outside_window")
        draft = read(path / "plan.json")
        receipt = jg.morning(day, draft["jg"])
        if receipt["status"] != "confirmed":
            raise ValueError(receipt["note"])
        stamp = clock()
        if not confirmation_window(day, stamp, overnight=overnight,decision=today if early else None):
            raise ValueError("ペーパー注文の確定時間を過ぎました")
        seal(path / "morning.json", dict(day=day, filed=stamp.isoformat(timespec="seconds"), jg=receipt))
        return dict(status="complete", confirmed=day)

    through = max(d for d in calendar if d < today or (d == today and now >= daily.ledger.clock(d, "15:30")))
    target = calendar[calendar.index(through) + 1]
    closings = sorted(BOOK.glob("20??-??-??/closing.json"))
    last = read(closings[-1]) if closings else {}
    closed = []
    for day in (d for d in calendar if START <= d <= through and d > last.get("day", "")):
        path = BOOK / day
        decision = calendar[calendar.index(day)-1]
        source = source_receipt(day)
        missing = day >= REFERENCE_START and not (path / "plan.json").is_file()
        if missing:
            evening = jg.evening(decision, day)
            draft = dict(jg=evening, account=engine.plan(day, decision, last.get("account", {}), evening["rows"], calendar))
        else:
            draft = read(path / "plan.json")
        if not missing and (draft["day"] != day or draft["decision"] != decision or draft["filed"] >= day + "T09:00"):
            raise ValueError("寄り前固定計画を確認できません")
        # If a scheduled retry was missed, the source account's immutable preopen
        # confirmation still proves what was known before the auction.
        morning = (read(path / "morning.json")["jg"] if (path / "morning.json").is_file()
                   else jg.morning(day, draft["jg"]))
        if morning["status"] not in ("confirmed", "reconstructed"):
            raise ValueError(morning["note"])
        rows = jg.settled(day, morning)
        state = engine.close(day, decision, last.get("account", {}), rows, draft["account"], calendar)
        if source_receipt(day) != source:
            raise ValueError("締め中にデータが更新されました")
        result = dict(day=day, filed=clock().isoformat(timespec="seconds"), source=source, jg=morning,
                      account=state, previous=last.get("account", {}).get("nav", CAPITAL))
        if missing or morning["status"] == "reconstructed":
            result["reconstruction"] = dict(reconstruction(day, decision), plan=draft)
        seal(path / "closing.json", result)
        last = result
        closed.append(day)
    planned = None
    if target >= START and not (BOOK / target / "plan.json").exists():
        if now >= daily.ledger.clock(target, "09:00"):
            raise ValueError("寄り付き後の計画生成はできません")
        source = source_receipt(through)
        if source["data_through"] != through:
            raise ValueError("取得日と計画の判定日が一致しません")
        evening = jg.evening(through, target)
        account = engine.plan(target, through, last.get("account", {}), evening["rows"], calendar)
        stamp = clock()
        if stamp >= daily.ledger.clock(target, "09:00") or source_receipt(through) != source:
            raise ValueError("計画の受付終了またはデータ変更")
        filed = stamp.isoformat(timespec="seconds")
        if not (BOOK / "account.json").exists():
            seal(BOOK / "account.json", dict(id=ACCOUNT, first_day=START, registered=filed, initial_cash=CAPITAL,
                                             initial_positions=[], description=DESCRIPTION, research_spec="shared"))
        seal(BOOK / target / "plan.json", dict(day=target, decision=through, filed=filed, source=source,
                                               jg=evening, account=account, mode="paper", measured_cost=None))
        planned = target
    return dict(status="complete" if closed or planned else "already_complete", planned=planned, closed=closed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("update", "morning", "overnight"))
    try:
        with daily.holdout.book_lock(BOOK):
            result = run(parser.parse_args().phase, daily.ledger.now, daily.paper_inputs.local_calendar())
    except Exception as exc:
        print(json.dumps(dict(status="pending", reason=f"{type(exc).__name__}: {exc}")))
        raise SystemExit(2)
    print(json.dumps(result))
