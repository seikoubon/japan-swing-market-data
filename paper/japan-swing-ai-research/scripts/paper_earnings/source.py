"""Read-only paper-study inputs from the shared archive and optional J-Quants GETs."""
from datetime import date, datetime, timedelta
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
TRADING = BASE.parent / "japan-swing-trading"
ARCHIVE = TRADING / "data"
RESEARCH = BASE / "paper_runtime/global-quant-first-pass-20261123"
FREEZE = BASE / "paper_runtime/earnings-max-followup-20261123/freeze.md"
JST = ZoneInfo("Asia/Tokyo")
WARMUP = "2024-01-01"
OFFICIAL_END = "2027-12-31"
JPX_HOLIDAYS = {
    "2026-01-01","2026-01-02","2026-01-12","2026-02-11","2026-02-23","2026-03-20",
    "2026-04-29","2026-05-04","2026-05-05","2026-05-06","2026-07-20","2026-08-11",
    "2026-09-21","2026-09-22","2026-09-23","2026-10-12","2026-11-03","2026-11-23","2026-12-31",
    "2027-01-01","2027-01-11","2027-02-11","2027-02-23","2027-03-22","2027-04-29",
    "2027-05-03","2027-05-04","2027-05-05","2027-07-19","2027-08-11","2027-09-20",
    "2027-09-23","2027-10-11","2027-11-03","2027-11-23","2027-12-31",
}
API = {
    "prices": ("Date","/equities/bars/daily"),
    "master": ("Date","/equities/master"),
    "indices": ("Date","/indices/bars/daily/topix"),
    "financials": ("DiscDate","/fins/summary"),
    "earnings_dates": ("PubDate","/fins/earnings-date"),
}
FIELDS = {
    "prices": "Date Code O H L C Vo Va AdjFactor ExRT",
    "master": "Date Code Mkt ProdCat S33",
    "indices": "Date Code O C",
    "earnings_dates": "PubDate Code FQName FYE SchDate CoName CoNameEn",
    "financials": "DiscDate Code DiscNo DiscTime DocType CurFYSt CurFYEn CurPerType CurPerEn",
}
sys.path.insert(0,str(RESEARCH))
sys.path.append(str(TRADING/"src"))
import common as frozen
import idea1


class InputsUnavailable(RuntimeError):
    pass


def iso(d):
    return date.fromisoformat(str(d)).isoformat()


def jtime(day, clock):
    return datetime.fromisoformat(f"{day}T{clock}").replace(tzinfo=JST)


def finance_final(day):
    return jtime((date.fromisoformat(day) + timedelta(days=1)).isoformat(), "00:30:00")


def closed_financials_verified(checkpoint, day, cutoff, *, evening=False):
    observed = checkpoint.get("closed_financials", {}).get(day)
    if not observed or checkpoint.get("end", "") < day:
        return False
    seen = datetime.fromisoformat(observed)
    earliest = jtime(day, "18:00:00") if evening else finance_final(day)
    return seen.tzinfo is not None and earliest <= seen and (cutoff is None or seen <= cutoff)


def stamp():
    return datetime.now(JST)


def hashjson(obj):
    return sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def session_days(root):
    files = sorted((root/"clean/calendar").glob("*.parquet"))
    if not files:
        raise InputsUnavailable("取引カレンダーが未保存")
    prior = duckdb.read_parquet([str(p) for p in files]).filter(
        "Date BETWEEN '2024-01-01' AND '2025-12-31' AND HolDiv IN ('1','2')").project("Date::VARCHAR").distinct().df()
    published = [d for d in pd.bdate_range("2026-01-01",OFFICIAL_END).strftime("%Y-%m-%d") if d not in JPX_HOLIDAYS]
    return np.array(sorted(prior.iloc[:,0].tolist())+published)


def tidy(df, name):
    for col in ("Date","PubDate","SchDate","DiscDate","CurFYSt","CurFYEn","CurPerEn"):
        if col in df:
            df[col] = pd.to_datetime(df[col],errors="coerce")
    for col in ("O","H","L","C","Vo","Va","AdjFactor"):
        if col in df:
            df[col] = pd.to_numeric(df[col],errors="coerce")
    for col in ("Code","Mkt","ProdCat","S33","DiscTime","DiscNo","FYE","ExRT","FQName","CurPerType","DocType"):
        if col in df:
            df[col] = df[col].map(lambda v: str(v) if pd.notna(v) and v!="" else None)
    return df


class Feed:
    def __init__(self, archive, store, cutoff=None, *, overnight=False, reference=False):
        self.archive, self.store, self.cutoff = archive,store,cutoff
        self.reference = reference
        self.con = duckdb.connect(config={"threads":3})
        self.checkpoint = {}
        self.cloud = {}
        state = archive/"state.json"
        if state.is_file():
            self.checkpoint = json.loads(state.read_text(encoding="utf-8")).get("incremental_update",{})
        cloud = store/"r2/active.json"
        if cutoff:
            receipt = store/"r2"/("overnight" if overnight else "morning")/(cutoff.date().isoformat()+".json")
            if overnight and not receipt.is_file():
                raise InputsUnavailable("前夜のR2受信証跡がありません")
            if receipt.is_file():
                cloud = receipt
        if cloud.is_file() and not reference:
            record=json.loads(cloud.read_text(encoding="utf-8"))
            retrieved=datetime.fromisoformat(record["retrieved_at"])
            remote_end=record["checkpoint"].get("end","")
            frozen = cutoff is not None and bool(record.get("object_cache"))
            if (not cutoff or retrieved<=cutoff) and (frozen or remote_end>=self.checkpoint.get("end","")):
                self.cloud=record
                self.checkpoint=record["checkpoint"]

    def cached(self, name, day, earliest=None):
        folder = self.store/"feed"/name/day
        for path in sorted(folder.glob("*.json"),reverse=True):
            data = json.loads(path.read_text(encoding="utf-8"))
            seen=datetime.fromisoformat(data["retrieved_at"])
            if (not self.cutoff or seen<=self.cutoff) and (not earliest or seen>=earliest):
                return data
        return None

    def archive_covers(self, day, earliest=None):
        saved = self.checkpoint
        return bool(saved.get("end","") >= day and
                    (not self.cutoff or datetime.fromisoformat(saved["completed_at"])<=self.cutoff) and
                    (not earliest or datetime.fromisoformat(saved["completed_at"])>=earliest))

    def scope_available(self, name, day, earliest=None, closed_financials=False):
        covered = self.archive_covers(day, earliest) and (
            not closed_financials or closed_financials_verified(self.checkpoint, day, self.cutoff)
        )
        return covered or self.cached(name, day, earliest) is not None

    def pull_scope(self, scopes):
        pending = [(name, day) for name, day, *requirements in scopes
                   if not self.scope_available(name, day, *requirements)]
        if not pending:
            return
        if not os.getenv("JQUANTS_API_KEY"):
            missing = ", ".join(f"{n} {d}" for n,d in pending[:6])
            raise InputsUnavailable(f"同期済み入力が不足（{missing}）。ローカルにJQUANTS_API_KEYの設定なし")
        if self.cutoff and stamp()>=self.cutoff:
            raise InputsUnavailable("08:30までに必要データを取得できず、当朝の版を確定できない")
        from japan_swing.client import APIError, Client
        client = Client()
        try:
            for name, day in pending:
                endpoint = API[name][1]
                try:
                    rows = [r for page in client.pages(endpoint,{"date":day}) for r in page["data"]]
                except APIError as exc:
                    raise InputsUnavailable(str(exc)) from exc
                observed = stamp()
                if self.cutoff and observed>self.cutoff:
                    raise InputsUnavailable("APIの全ページ取得が08:30の判断時点に間に合わなかった")
                field = API[name][0]
                if any(r.get(field)!=day for r in rows):
                    raise InputsUnavailable(f"{name}の取得日が要求範囲と一致しない")
                if name in ("prices","master","indices") and not rows:
                    raise InputsUnavailable(f"{name} {day} が未配信")
                data = dict(retrieved_at=observed.isoformat(),endpoint=endpoint,date=day,sha256=hashjson(rows),rows=rows)
                folder = self.store/"feed"/name/day
                folder.mkdir(parents=True,exist_ok=True)
                path = folder/(observed.strftime("%Y%m%dT%H%M%S%f")+".json")
                temp = path.with_suffix(".new")
                temp.write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
                temp.replace(path)
        finally:
            client.close()

    def frame(self, name, start, last):
        field = API[name][0]
        columns = FIELDS[name].split()
        object_cache=self.cloud.get("object_cache")
        paths = {} if object_cache else {p.relative_to(self.archive).as_posix():p
                                         for p in (self.archive/"clean"/name).glob("*.parquet")}
        for relative,key in self.cloud.get("objects",{}).items():
            if relative.startswith(f"clean/{name}/"):
                paths[relative]=Path(object_cache or self.store/"r2/objects")/key
        files = [p for rel,p in sorted(paths.items()) if start[:7]<=Path(rel).stem<=last[:7]]
        if object_cache:
            versions = self.cloud.get("object_versions", {})
            for path in files:
                try:
                    version = path.stat()
                    identity = [version.st_dev,version.st_ino,version.st_size,version.st_mtime_ns,version.st_ctime_ns]
                    if versions.get(path.name) != identity:
                        with path.open("rb") as stream:
                            if file_digest(stream,"sha256").hexdigest() != path.name:
                                raise InputsUnavailable("固定したR2入力のSHA-256が一致しません")
                except FileNotFoundError:
                    raise InputsUnavailable("固定したR2入力のファイルが欠損しています") from None
        parts = []
        if files:
            raw = self.con.read_parquet([str(p) for p in files],union_by_name=True).filter(f"{field} BETWEEN '{start}' AND '{last}'")
            source = [col if col in raw.columns else f"NULL AS {col}" for col in columns]
            # Later synchronization may supply a prior session's published closing bars.
            if self.reference and name in ("prices","master","indices") and last >= self.cutoff.date().isoformat():
                raise InputsUnavailable("事後補算の市場入力は前営業日までです")
            if self.cutoff and not (self.reference and name in ("prices","master","indices")):
                raw = raw.filter(f"try_cast(_observed_at AS TIMESTAMPTZ)<=TIMESTAMPTZ '{self.cutoff.isoformat()}'")
            parts.append(raw.project(",".join(source+["_observed_at","_row_hash"])).df())
        for p in sorted((self.store/"feed"/name).glob("*")):
            if not p.is_dir() or not start<=p.name<=last:
                continue
            data = self.cached(name,p.name)
            if data is None:
                continue
            if self.archive_covers(p.name,datetime.fromisoformat(data["retrieved_at"])):
                continue
            direct = pd.DataFrame(data["rows"])
            # Archive rows for a refreshed day are superseded by that day's full response.
            parts = [x.loc[pd.to_datetime(x[field]).dt.strftime("%Y-%m-%d").ne(p.name)] for x in parts]
            if direct.empty:
                continue
            if name=="indices" and "Code" not in direct:
                direct["Code"] = "0000"
            direct["_observed_at"] = data["retrieved_at"]
            direct["_row_hash"] = [hashjson(r) for r in data["rows"]]
            parts.append(direct.reindex(columns=columns+["_observed_at","_row_hash"]))
        empty = pd.DataFrame(columns=columns+["_observed_at","_row_hash"])
        return tidy(pd.concat(parts,ignore_index=True) if parts else empty,name)


class Tape:
    """Information through the preceding session only."""
    def __init__(self, feed, days, previous):
        self.dates = days
        self.days = {d:i for i,d in enumerate(days)}
        self.data_end = self.days[previous]
        px = feed.frame("prices",WARMUP,previous)
        master = feed.frame("master",WARMUP,previous)
        ix = feed.frame("indices",WARMUP,previous)
        ix = ix[ix.Code.eq("0000")]
        for name,d in [("prices",px),("master",master),("TOPIX",ix)]:
            if d.empty or d.Date.max().strftime("%Y-%m-%d")!=previous:
                raise InputsUnavailable(f"{name}の前営業日 {previous} が未保存")
            if d.duplicated(["Date","Code"]).any():
                raise InputsUnavailable(f"{name}の日付・銘柄キーが重複")
        self.codes = np.sort(px.Code.dropna().unique()).astype(str)
        self.ids = {c:j for j,c in enumerate(self.codes)}
        shape = (self.data_end+1,len(self.codes))
        i = days.searchsorted(px.Date.dt.strftime("%Y-%m-%d"))
        j = px.Code.map(self.ids).to_numpy(int)
        if not (days[i]==px.Date.dt.strftime("%Y-%m-%d").to_numpy()).all():
            raise InputsUnavailable("株価と取引カレンダーが不一致")
        for key,col in [("close","C"),("volume","Vo"),("value","Va"),("factor","AdjFactor")]:
            a = np.full(shape,np.nan,np.float32)
            a[i,j] = px[col].to_numpy()
            setattr(self,key,a)
        rights = np.zeros(shape,bool)
        rights[i,j] = px.ExRT.eq("3").to_numpy()
        master = master[master.Code.isin(self.ids)&master.Mkt.isin(frozen.MARKETS)&master.ProdCat.eq("011")]
        mi = days.searchsorted(master.Date.dt.strftime("%Y-%m-%d"))
        mj = master.Code.map(self.ids).to_numpy(int)
        self.sector = np.zeros(shape,bool)
        self.sector[mi,mj] = True
        valid = (self.close>0)&(self.volume>0)&(self.factor>0)&~rights
        self.scale = np.cumprod(np.where((self.factor>0)&~rights,self.factor,1.),axis=0,dtype=np.float64)
        self.run = np.zeros(shape,np.int16)
        for t in range(len(self.run)):
            self.run[t] = np.where(valid[t],self.run[t-1]+1,0)
        self.topix_c = np.full(shape[0],np.nan)
        self.topix_c[days.searchsorted(ix.Date.dt.strftime("%Y-%m-%d"))]=ix.C
        self.close_return = frozen.Market.close_return.__get__(self)


def earnings(feed,tape,day):
    since = (date.fromisoformat(day)-timedelta(days=180)).isoformat()
    plans = feed.frame("earnings_dates",since,(date.fromisoformat(day)-timedelta(days=1)).isoformat())
    docs = feed.frame("financials",WARMUP,day)
    before = docs.DiscDate.lt(pd.Timestamp(day)) | (docs.DiscDate.eq(pd.Timestamp(day))&docs.DiscTime.le("08:30:00"))
    docs = docs[before]
    # The frozen extractor resolves first filings and same-date schedule conflicts.
    def relation(name, _months=None):
        if name=="earnings_dates":
            return frozen.db.from_df(plans).project(
                "Code,FQName,FYE,PubDate::DATE AS PubDate,SchDate::DATE AS SchDate")
        return frozen.db.from_df(docs).project(
            "Code, DiscDate::DATE AS DiscDate, try_cast(DiscTime AS TIME) AS DiscTime, DiscNo, DocType, "
            "CurFYSt::DATE AS CurFYSt, CurFYEn::DATE AS CurFYEn, CurPerType, CurPerEn::DATE AS CurPerEn")
    with patch.object(frozen,"panel",relation):
        observed = frozen.Earnings(tape)
    observed.reset()
    observed.through(tape.days[day])
    observed.state = {key:(pub,str(plan) if pd.notna(plan) else None)
                      for key,(pub,plan) in observed.state.items() if pd.notna(key[2])}
    return observed,plans
