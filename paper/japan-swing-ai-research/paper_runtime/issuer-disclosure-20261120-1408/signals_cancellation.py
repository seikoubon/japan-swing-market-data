"""Use official dates of purchase resolutions that commit to cancelling the bought shares."""
import json

import numpy as np
import pandas as pd

from disclosures import OUT, engine

INPUTS = ("cancellation-source.json",)


def select(_frame, _actions):
    book = json.loads((OUT / INPUTS[0]).read_text(encoding="utf-8"))
    dates = np.load(engine.base.FLAGS, allow_pickle=False)["dates"]
    rows = []
    for row in book["episodes"]:
        assert row["code"] in book["cohort"]
        date, code = row["date"], row["code"]
        subsequent = str(dates[dates.searchsorted(date, side="right")])
        rows.append({"entry": subsequent, "stamp": pd.Timestamp(date + " 23:59:59"),
                     "score": 1.0, "DiscNo": f"Buyback-cancel-{code}-{date}", **row})
    return {"IDR28": pd.DataFrame(rows)}
