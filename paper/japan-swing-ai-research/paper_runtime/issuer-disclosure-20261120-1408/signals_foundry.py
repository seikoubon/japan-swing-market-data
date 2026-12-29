"""Use dated TSMC releases only when sales guidance and wafer volume agree."""
import json

import numpy as np
import pandas as pd

from disclosures import OUT, engine

INPUTS = ("foundry-source.json",)


def select(_frame, _actions):
    book = json.loads((OUT / INPUTS[0]).read_text(encoding="utf-8"))
    dates = np.load(engine.base.FLAGS, allow_pickle=False)["dates"]
    selected = []
    for r in book["episodes"]:
        score = min(r["wafers_now"] / r["wafers_before"] - 1,
                    ((r["forecast_low"] + r["forecast_high"]) / 2) / r["actual_sales_usdb"] - 1)
        if score <= 0 or r.get("withhold"):
            continue
        date = r["date"]
        entry = str(dates[dates.searchsorted(date, side="right")])
        for code in book["suppliers"]:
            selected.append({"entry": entry, "code": code, "DiscNo": "TSMC-" + r["quarter"],
                             "stamp": pd.Timestamp(date + " 23:59:59"), "release_issuer": "TSMC",
                             "score": score, **r})
    fields = ["entry", "code", "DiscNo", "stamp", "release_issuer", "score"]
    return {"IDR23": pd.DataFrame(selected) if selected else pd.DataFrame(columns=fields)}
