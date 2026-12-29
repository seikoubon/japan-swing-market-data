"""Read origin results, archived candidate ranks, and the frozen case inventory."""

from collections import defaultdict
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import csv
import json
import zipfile

import numpy as np
import pandas as pd

import account

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent
REPORTS = PREVIOUS.parent
ROOT = REPORTS.parent
ARCHIVE = None
ISSUER = REPORTS / "issuer-disclosure-20261120-1408"
HOURS = {tag for tag in ("hour-2m-20261119","hour-2m-20261119-2213","hour-2m-20261119-2318","hour-2m-20261120-0041")}
W_LONG = "paper_runtime/open-close-hour-zero-20261119"
W_SHORT = "paper_runtime/short-open-close-hour-20261119"
W_EARLY = "paper_runtime/open-close-exploration-20261119"
W_PAIR = "paper_runtime/h288-paper-pair-review-20261119"
W_REFILL = "paper_runtime/paper-2m-h206-r076-20261119/lot-refill"


def json_data(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def scope():
    rows = csv_rows(PREVIOUS/"scope.csv")
    assert len(rows)==len({r["id"] for r in rows})==2492
    return rows


@lru_cache(maxsize=12)
def originals(study):
    root = REPORTS/study
    return {(r["id"], r.get("account","")):r for r in csv_rows(root/"results.csv")}


@lru_cache(maxsize=1)
def issuer_files():
    return {r["id"]:ISSUER/r["summary_file"] for r in json_data(ISSUER/"registry.json")["all_results"]}


class SavedData:
    def __init__(self, market, index):
        self.market = market
        self.index = index
        self.trade_session = {str(market.dates[t]):t for t in market.sessions}
        self.previous_date = {str(market.dates[t]):str(market.dates[t-1]) for t in market.sessions}
        self.zip = zipfile.ZipFile(ARCHIVE)
        self.files = set(self.zip.namelist())
        self.weight_cache = None

    def read(self, path):
        if isinstance(path,Path):
            if not path.exists():
                raise FileNotFoundError(path)
            source = path
        elif path in self.files:
            source = BytesIO(self.zip.read(path))
        else:
            source = ROOT/path
            if not source.is_file():
                raise FileNotFoundError(path)
        try:
            return pd.read_csv(source, compression="gzip" if str(path).endswith(".gz") else None,
                               dtype={"day":str,"decision":str,"code":str,"side":str})
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    def file_exists(self, path):
        return path in self.files or (ROOT/path).is_file()

    def ranks(self, frame, direction=None):
        if frame.empty:
            return {}
        assert set(("day","decision","rank","code")).issubset(frame)
        subset = ["day","decision","rank","code"]
        if direction is None:
            subset.append("side")
        result = defaultdict(list)
        for d,prev,r,c,*side in frame[subset].itertuples(index=False,name=None):
            if d not in self.trade_session:
                continue
            t = self.trade_session[d]
            if prev!=self.previous_date[d] or not isinstance(c,str) or c not in self.market.code_index:
                raise ValueError(f"保存候補の取引日・コードが不一致 {d} {prev} {c}")
            sign = direction if direction is not None else {"buy":1,"short":-1}[side[0]]
            pos = self.market.code_index[c]
            b = self.market.b[t-1,pos]
            result[t].append((int(r),c,str(b["ep"]),float(b["v"]),sign))
        for day,values in result.items():
            values.sort(key=lambda x: (-x[4],x[0]))
            if len({(x[4],x[0]) for x in values}) != len(values):
                raise ValueError(f"保存順位が重複 {self.market.dates[day]}")
        return dict(result)

    @lru_cache(maxsize=56)
    def workplace_case(self, id_, family):
        path = (f"{W_EARLY}/{id_}/orders.csv" if family=="early" else
                f"{W_LONG if family=='buy' else W_SHORT}/cases/{id_}/orders.csv.gz")
        frame = self.read(path)
        direction = -1 if family=="short" else 1
        return self.ranks(frame,direction), self.intraday(frame,direction), path

    def intraday(self, orders, direction=1):
        out = {f"oc_{s}_{k}":0. for s in ("2022","2023","total") for k in ("pnl","topix","excess")}
        out.update({"oc_trades":0,"oc_2022_trades":0,"oc_2023_trades":0})
        if orders.empty:
            return out
        filled = orders.get("filled",orders.get("shares"))
        if filled is None:
            raise ValueError("注文台帳に約定数量欄がない")
        q = orders.loc[filled>0]
        if q.empty:
            return out
        assert q.day.isin(self.index.day).all()
        dates = q.day.map(self.index.day).to_numpy(dtype=int)
        if "entry_yen" in q:
            notionals = q.entry_yen.to_numpy(dtype=float)
        elif "open_gross" in q:
            notionals = q.open_gross.to_numpy(dtype=float)
        else:
            price = q["open_yen"] if "open_yen" in q else q["open"]
            notionals = (price * filled.loc[q.index]).to_numpy(dtype=float)
        if "side" in q:
            signs = q.side.map({"buy":1,"short":-1,"sell":-1}).to_numpy(dtype=float)
        else:
            signs = direction
        pnl = q.pnl.to_numpy(dtype=float)
        basis = notionals*signs*self.index.holding_return[dates,dates]
        if not (np.isfinite(notionals).all() and np.isfinite(pnl).all() and np.isfinite(basis).all()):
            raise ValueError("寄り引け約定値・損益・TOPIXに欠損")
        for y in ("2022","2023","total"):
            ix = (dates<=self.index.last["2022"] if y=="2022" else dates>self.index.last["2022"] if y=="2023"
                  else np.ones(len(dates),dtype=bool))
            out[f"oc_{y}_pnl"], out[f"oc_{y}_topix"] = float(pnl[ix].sum()),float(basis[ix].sum())
            out[f"oc_{y}_excess"] = out[f"oc_{y}_pnl"]-out[f"oc_{y}_topix"]
            out["oc_trades" if y=="total" else f"oc_{y}_trades"] = int(ix.sum())
        return out

    def origin_orders(self, row):
        id_, original = row["id"],row["original_id"]
        group = row["source_group"]
        study = group.rsplit("・",1)[-1]
        if study in HOURS:
            variant = "pair" if id_.endswith("-pair") else "long"
            result = originals(study)[original,variant]
            return REPORTS/study/result["batch"]/(original+"-"+variant)/"orders.csv.gz", result
        if group == "開示材料探索20261120":
            p = issuer_files()[id_]
            return p.with_name("orders.csv.gz"),json_data(p)
        if group == "自宅200万円・資金配分":
            return REPORTS/"capital-first-20261119"/id_/"orders.csv.gz", originals("capital-first-20261119")[id_,""]
        if group == "職場・買い単独":
            return f"{W_LONG}/cases/{id_}/orders.csv.gz",{}
        if group == "職場・売り単独":
            return f"{W_SHORT}/cases/{id_}/orders.csv.gz",{}
        if group == "職場・寄り引け初回":
            return f"{W_EARLY}/{id_}/orders.csv",{}
        if group == "職場・買い売り組み合わせ":
            pair,allocation = original.split("/")
            return f"{W_PAIR}/accounts/paired/{pair.replace('+','_')}/{allocation}_mixed/orders.csv.gz",{}
        return None,{}

    def original_result(self, row):
        path, result = self.origin_orders(row)
        if path is None:
            return {"oc_data_note":"2022〜2023年の当該派生版の原約定記録なし"}
        try:
            output = self.intraday(self.read(path), -1 if row["direction"]=="売り単独" else 1)
            if "trades" in result:
                assert output["oc_trades"]==int(result["trades"]), path
            if "fills" in result:
                assert output["oc_trades"]==int(result["fills"]), path
            if "total_yen" in result:
                assert abs(output["oc_total_pnl"]-float(result["total_yen"]))<1e-5, path
            output["oc_data_note"] = "保存済み元取引"
            output["oc_orders_source"] = str(path)
            output["oc_capital"] = 2_000_000 if isinstance(path,Path) else 5_000_000
            output["oc_roundtrip_bp"] = 10 if row["source_group"]=="職場・寄り引け初回" else 0
            return output
        except Exception as exc:
            return {"oc_data_note":f"{type(exc).__name__}: {exc}"}

    def paired_ranks(self, buy,short):
        merged = {}
        for day in buy.keys() | short.keys():
            b,s = buy.get(day,()),short.get(day,())
            opposing = {x[1] for x in b}&{x[1] for x in s}
            merged[day] = tuple(x for queue in (b,s) for x in queue if x[1] not in opposing)
        return merged

    def workplace_ranks(self, row):
        group,id_ = row["source_group"],row["id"]
        if group in ("職場・買い単独","職場・売り単独","職場・寄り引け初回"):
            family = {"職場・買い単独":"buy","職場・売り単独":"short","職場・寄り引け初回":"early"}[group]
            ranks,_,path = self.workplace_case(id_,family)
            return ranks, path
        if group == "職場・買い売り組み合わせ":
            pair,_ = row["original_id"].split("/")
            buy,short = pair.split("+")
            b,_,pb = self.workplace_case(buy,"buy")
            s,_,ps = self.workplace_case(short,"short")
            return self.paired_ranks(b,s), pb+" | "+ps
        raise NotImplementedError("繰り下げ版の保存済み全順位は2024年以降のみ。2022〜2023年用に復元が必要")

    def dynamic_weights(self, row):
        path,_ = self.origin_orders(row)
        if isinstance(path,str):
            daily = self.read(path.rsplit("/",1)[0]+"/daily.csv")
            if "buy_weight" in daily:
                weights = dict(zip(daily.day,daily.buy_weight))
                assert set(weights)==set(self.trade_session) and set(weights.values()) <= {.4,.5,.6}
                return weights
        raise ValueError("併用の前日TOPIX配分記録が見つからない")
