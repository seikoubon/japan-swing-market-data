"""Check the new directional allocations and in-hold split accounting."""

from datetime import date, timedelta
from pathlib import Path
import json
import math

import account


class ExampleDay:
    def __init__(self,t,signals):
        self.date = date(2022,1,4)+timedelta(days=t)
        self.session = t
        self.signals = signals

    def get(self,code):
        t = self.session
        opening = 1000.0 if t<3 else 500.0
        closing = 1000.0 if t<3 else (550.0 if t<5 else 600.0)
        return (self.date,t,code,"1",opening,closing,200_000.,.5 if t==3 else 1.,None,True)

    def execution(self,code):
        return dict(high=1100.,low=450.,value=500_000_000.,average_volume=200_000.,
                    average_value=500_000_000.,product=11,market=1)


class ExampleInput:
    def __init__(self,mode):
        long = (1,"11110","1",200_000.,1)
        short = (1,"22220","1",200_000.,-1)
        self.side_slots = {1:5,-1:5}
        self.default_buy_weight = {"buy":1.,"short":0.,"dynamic":.5}[mode]
        self.buy_weight = {"2022-01-05":.6} if mode=="dynamic" else {}
        first = {"buy":[long],"short":[short],"dynamic":[long,short]}[mode]
        self.sequence = [ExampleDay(i,first if i in (0,1) else []) for i in range(12)]
        self.meta = dict(days=[(d.date.isoformat(),d.session,2) for d in self.sequence],rows=24)

    def days(self,strategy):
        return ((day.date,day) for day in self.sequence)

    def candidates(self,bars,*_):
        return bars.signals


def main():
    simulate,digest = account.simulator()
    results = []
    for mode,expected in (
        ("buy",{1:(300,60_000)}),
        ("short",{-1:(300,-60_000)}),
        ("dynamic",{1:(200,40_000),-1:(100,-20_000)}),
    ):
        cfg = account.pilot.swing.ExecutionConfig(capital=2_000_000,hold_days=5,
            max_positions=10 if mode=="dynamic" else 5,fee_bps=0,slippage_bps=0,impact_bps_at_one_percent=0)
        result,_ = simulate(ExampleInput(mode),cfg,paired=mode=="dynamic")
        assert len(result["orders"])==len(result["trades"])==len(expected), mode
        for trade in result["trades"]:
            quantity,pnl = expected[trade["direction"]]
            assert trade["shares"] == quantity*2 and trade["holding_sessions"] == 5
            assert trade["entry_date"]=="2022-01-05" and trade["exit_date"]=="2022-01-09"
            assert trade["cost"]==quantity*1000
            assert trade["pnl"]==pnl
        equity = result["curve"][-1]["equity"]
        assert math.isclose(equity,2_000_000+sum(v[1] for v in expected.values()))
        results.append(dict(mode=mode,equity=equity,trades=result["trades"]))
    out = Path(__file__).resolve().with_name("account-checks.json")
    out.write_text(json.dumps(dict(engine_sha256=digest,passed=results),ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"validated {len(results)} cases")


if __name__=="__main__":
    main()
