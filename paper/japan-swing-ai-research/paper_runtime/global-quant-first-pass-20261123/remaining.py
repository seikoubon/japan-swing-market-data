"""Check the available inputs for ideas 4, 5, 7 and 8."""
from common import Market, ROOT, db, np, panel, pd, save

INPUTS = ROOT / "tmp/global_quant_leads_20261123/inputs"


def buyback(m):
    examples = []
    for code, pub, shares, yen, market, file in [
        ("80530", "2026-09-04", 47_653_100, 79_999_985_850, "Prime", "buyback-sumitomo.txt"),
        ("77330", "2025-11-04", 27_630_600, 49_999_914_249, "Prime", "buyback-olympus.txt"),
        ("44770", "2025-04-07", 2_665_000, 1_001_076_063, "Growth", None),
    ]:
        if file:
            source = (INPUTS / file).read_text(encoding="utf-8")
            assert f"{shares:,}" in source and f"{yen:,}" in source and "市場買付" in source
        j = m.ids[code]
        t = m.days[pub]
        master = panel("master", [pub]).filter(f"Code='{code}' AND Date='{pub}'").project("Mkt,MktNm,ProdCat").fetchall()
        assert len(master) == 1 and master[0][2] == "011"
        basis = yen/shares
        r = dict(code=code, publication=pub, shares=shares, total_yen=yen, average_yen=basis,
                 threshold_yen=.8*basis, market=market, master=master[0], source=file or "prior report with linked BASE original")
        if market == "Growth":
            series = m.close[t:t+121, j].astype(float) * (m.scale[t, j] / m.scale[t:t+121, j])
            below = series < basis*.8
            crossed = np.flatnonzero(~below[:-1] & below[1:] & np.isfinite(series[:-1]) & np.isfinite(series[1:]))+1
            r.update(observed_days=int(np.isfinite(series[1:]).sum()), start=m.dates[t+1], end=m.dates[t+120],
                     min_close=float(np.nanmin(series[1:])), factor_values=np.unique(m.factor[t+1:t+121,j]).tolist(),
                     first_cross=m.dates[t+crossed[0]] if len(crossed) else None, orders=int(bool(len(crossed))))
        examples.append(r)
    return examples


def meetings(m):
    records = []
    for code, announce, event, text, source, constraint in [
        ("77350", "2025-10-31", "2025-12-16", "2025年12月16日", "screen-notice.txt", "earnings_co_release"),
        ("21810", "2026-05-14", "2026-07-06", "2026年7月6日", "persol-notice.txt", "earnings_co_release"),
        ("91600", "2025-06-20", "2025-07-09", None, None, "general_registration"),
        ("69810", "2026-10-30", "2026-11-30", None, None, "event_exit_past_saved_end_and_first_notice_unverified"),
    ]:
        if source:
            assert text in (INPUTS/source).read_text(encoding="utf-8")
        j = m.ids[code]
        entry = m.dates.searchsorted(announce, side="right")
        event_day = m.days[event]
        out = event_day-1
        r = dict(code=code, announcement=announce, event=event, candidate_open=m.dates[entry],
                 candidate_exit=m.dates[out], source=source or "prior report with linked originals",
                 market_days_to_event=int(event_day-entry), disposition=constraint,
                 raw_open=float(m.opening[entry,j]), raw_exit=float(m.close[out,j]) if out <= m.data_end else None)
        records.append(r)
    return records


def etf(m):
    codes = tuple(f"{code}0" for code in range(1617, 1634))
    ids = [m.ids[c] for c in codes]
    months = pd.date_range("2021-01-01", m.dates[m.data_end], freq="MS").date
    separate = panel("financials", months).filter(f"Code IN {codes}").aggregate("count(*)").fetchall()[0][0]
    event_data = ROOT / "paper_runtime/japan-calendar-events-20261122/dividend-stock-events.csv"
    stock_events = db.read_csv(str(event_data), dtype={"code":"VARCHAR"}).filter(f"code IN {codes}").aggregate("count(*)").fetchall()[0][0]
    valid_open = (m.opening[:,ids] > 0) & (m.volume[:,ids] > 0)
    valid_close = (m.close[:,ids] > 0) & (m.volume[:,ids] > 0)
    history = (valid_close & (m.factor[:,ids] > 0)).all(axis=1)
    data = []
    for name, first, last in m.stages(None):
        allrows = np.arange(first,last+1)
        mstart = [t for t in allrows if m.dates[t][:7] != m.dates[t-1][:7]]
        data.append(dict(period=name, sessions=len(allrows), all_bars=int((valid_open & valid_close)[allrows].all(axis=1).sum()),
                         months=len(mstart),
                         rank_start_end_closes=sum(bool(valid_close[[t-253,t-1]].all()) for t in mstart),
                         complete_rank_price_only=sum(bool(history[t-253:t].all()) for t in mstart),
                         complete_day1_open_close=sum(bool((valid_open & valid_close)[t].all()) for t in mstart),
                         complete_days2_3_open_close=sum(bool(t+2<=last and valid_open[t+1].all()
                                                               and valid_close[t+2].all()) for t in mstart)))
    return dict(etfs=len(ids), disclosure_rows=separate, stock_dividend_ledger_rows=stock_events,
                fund_calendar_path="paper_runtime/hour-2m-20261120-0041/fund-distribution-calendar.json",
                coverage=data, implemented_orders=0)


def run():
    m = Market()
    from common import DATA
    sources = {name: sorted(p.name for p in (DATA.parent / name).iterdir() if p.is_dir()) for name in ["clean","raw"]}
    save("remaining-inputs.json", {"idea4_examples": buyback(m), "idea5_examples": meetings(m),
                                   "idea7_bars": etf(m),
                                   "idea8": {"data_product_dirs": sources, "available_minute_sessions": 0}})


if __name__ == "__main__":
    run()
