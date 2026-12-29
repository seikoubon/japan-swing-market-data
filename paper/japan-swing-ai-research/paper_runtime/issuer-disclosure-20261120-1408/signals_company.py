"""Test comparable issuer-published materials in one issuer and its fixed supplier list."""
import json

import numpy as np
import pandas as pd

from disclosures import OUT, engine

INPUTS = ("company-source.json",)


def select(_frame, _actions):
    book = json.loads((OUT / "company-source.json").read_text(encoding="utf-8"))
    calendar = np.load(engine.base.FLAGS, allow_pickle=False)["dates"]
    fields = ["entry", "code", "DiscNo", "stamp", "release_issuer", "score", "source",
              "publication_date", "timing_basis", "with_earnings"]

    def event(date, code, release_id, score, source, with_earnings):
        pos = calendar.searchsorted(date, side="right")
        assert pos < len(calendar) and calendar[pos] > date
        return {"entry": str(calendar[pos]), "code": code, "DiscNo": release_id,
                "stamp": pd.Timestamp(date + " 23:59:59"), "release_issuer": "72030",
                "score": score, "source": source, "publication_date": date,
                "timing_basis": "会社公表日を確認。時刻は安全側の当日末を上限として記録。",
                "with_earnings": with_earnings}

    buybacks = [
        event(r["date"], "72030", "Toyota-buyback-" + r["date"], r["max_yen"], r["source"], r["with_earnings"])
        for r in book["buyback"] if r["kind"] == "new" and r["max_yen"] >= 100_000_000_000
    ]
    supplier = [
        event(r["date"], name["code"], r["disclosure_id"], r["new_thousand"] / r["old_thousand"] - 1, r["source"], True)
        for r in book["domestic_production"]
        if r["old_thousand"] is not None and r["new_thousand"] is not None and r["new_thousand"] > r["old_thousand"]
        for name in book["suppliers"]
    ]
    return {"IDR17": pd.DataFrame(buybacks, columns=fields), "IDR18": pd.DataFrame(supplier, columns=fields)}
