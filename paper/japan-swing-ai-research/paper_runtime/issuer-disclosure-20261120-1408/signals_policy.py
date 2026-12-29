"""Trade only explicitly dated dividend policy changes from the fixed company set."""
import json

import numpy as np
import pandas as pd

from disclosures import OUT, engine

INPUTS = ("policy-source.json",)
CASES = {"progressive": "IDR24", "doe": "IDR25"}


def select(_frame, _actions):
    book = json.loads((OUT / INPUTS[0]).read_text(encoding="utf-8"))
    dates = np.load(engine.base.FLAGS, allow_pickle=False)["dates"]
    events = {name: [] for name in CASES.values()}
    for r in book["episodes"]:
        assert r["code"] in book["cohort"]
        day = r["date"]
        entry = str(dates[dates.searchsorted(day, side="right")])
        events[CASES[r["kind"]]].append({
            "entry": entry, "stamp": pd.Timestamp(day + " 23:59:59"), "score": 1.0,
            "DiscNo": "Policy-" + r["code"] + "-" + day, **r,
        })
    return {key: pd.DataFrame(items) for key, items in events.items()}
