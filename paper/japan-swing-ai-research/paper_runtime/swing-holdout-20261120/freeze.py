"""Freeze the holdout list using only saved 2022–2023 outcomes."""

from collections import Counter
from datetime import datetime
from pathlib import Path
import csv
import hashlib
import json

OUT = Path(__file__).resolve().parent
REPORTS = OUT.parent
F = REPORTS / "swing-transfer-20261120/full"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not (OUT / "fixed-protocol.json").exists(), "Freeze is already saved"
    all_results = {r["id"]:r for r in rows(F/"all-2492-results.csv")}
    assert sum(r["existing_verdict"]=="見送り" for r in all_results.values())==44
    seen = rows(F/"promising-after-rejection.csv")
    included = []
    for row in seen:
        id_ = row["id"]
        assert row["promising_holds"]==all_results[id_]["promising_holds"]
        for hold in row["promising_holds"].split("/"):
            included.append((id_,hold,"見送りから浮上"))
    assert len(seen)==12 and len(included)==15
    assert {k for k,v in Counter(x[0] for x in included).items() if v==2}=={"NZ001","JZ02","JV03"}
    published = REPORTS/"research-review-20261120/report.html"
    assert "IDR26は5日・10日でも両年黒字・超過" in published.read_text(encoding="utf-8")
    included.extend(("IDR26",hold,"既存報告のスイング比較候補") for hold in ("5","10"))
    records = []
    for id_,hold,group in included:
        row = all_results[id_]
        k = f"d{hold}"
        assert row[f"{k}_state"]=="完了" and not int(row[f"{k}_unresolved"])
        for y in ("2022","2023"):
            assert float(row[f"{k}_{y}_pnl"])>0 and float(row[f"{k}_{y}_excess"])>0
        file = Path(row["rank_source"])
        records.append(dict(id=id_,hold_days=int(hold),cohort=group,name=row["name"],
                            direction=row["direction"],existing_intraday_verdict=row["existing_verdict"],
                            buy_slots=row["buy_slots"],short_slots=row["short_slots"],
                            baseline_source=str(file),source_sha256=hash_file(file),
                            **{f"{year}_{m}":row[f"{k}_{year}_{m}"]
                               for year in ("2022","2023") for m in ("pnl","excess","topix","trades")}))
    roster = OUT/"fixed-candidates.csv"
    with roster.open("w",encoding="utf-8-sig",newline="") as stream:
        out = csv.DictWriter(stream,fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)
    plan = {
        "frozen_jst":datetime.now().astimezone().isoformat(),
        "selection_data_period":["2022-01-04","2023-12-29"],
        "evaluation_period":["2024-01-04","2025-12-30"],
        "reserved_year":2026,
        "roster_sha256":hash_file(roster),
        "cohorts": {"見送りから浮上":{"strategies":12,"conditions":15},
                    "既存報告のスイング比較候補":{"strategies":1,"conditions":2}},
        "comparison_selection":"対象外のうち既存報告が両保有日数で両年黒字・TOPIX超過を明記したIDR26。試走の代表であるだけのPY002-pair、同一条件の年次TOPIX超過を確認できない従来のスイング台帳、全件CSVに結果のみ記録された案は比較候補に追加しない。",
        "sources":{str(p.relative_to(REPORTS)):hash_file(p) for p in
                   (F/"promising-after-rejection.csv",F/"all-2492-results.csv",F/"protocol.json",published)},
        "account":"同じfull/account.py・pilot.pyの口座・発注・決済処理。200万円、100株、往復0bp、配当・調整金なし。前日終値＋3%で予約、前日流動性1%上限、前日純資産と200万円の小さい方を資金枠とし、同一銘柄の再建て・資金再投入・保有枠は本検証に準拠。",
        "timing":"各案の元のシグナルと順位。寄り前に数量固定、寄りで建て、建てた営業日を1日目とした5日目または10日目の引けで決済。執行不能時は次の執行可能な引け。予定終了が2025年末を越える新規注文なし。最終確認用の2026年を参照しない。",
        "availability":"材料、公表時点、履歴の版を原記録と照合。確認できない入力をゼロ・後日確報などで埋めず、原条件を満たすデータが揃わない場合は判定不能。利用できた材料がある場合は範囲・除外数を明示。",
        "annual_pnl":"評価年最終営業日引けの純資産−前年末純資産（初年は200万円）。年次リターンは同差額÷年初純資産。前年末を持ち越した建玉は時価をまたいで差分計算。",
        "annual_topix":"各取引の建値金額×方向×（決済日指数終値÷建て日指数始値−1）。年末まで保有分は年末指数終値で時価評価し、前年末までの累積額との差で各年を得る。超過率の分母は戦略口座の年初純資産。",
        "annual_drawdown":"当該年の日次純資産。起点の高値に年初純資産を含め、当該年内で更新した最高値からの最大下落率。通期DDは連続した日次純資産。",
        "annual_trades":"ポジションごとの最後の決済日で年を割り当て、決済済みのポジションを一度数える。",
        "decision":"各年で口座損益>0かつTOPIX超過損益>0。両年が判定可能な条件を両年通過、片年のみ通過、両年未通過に区分。年内に買付・持越し建玉の双方がない、終期未決済、入力未確認で必要範囲を満たせない、実行例外の場合は判定不能とし理由を記録。戦略単位では両年通過の保有日数が一つ以上なら両年通過、なければ判定不能の条件があれば判定不能、次に片年のみ通過、次に両年未通過。異なる保有日数の年をつなぎ合わせない。",
        "outcome_seen_at_freeze":False,
    }
    (OUT/"fixed-protocol.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"{len(records)} conditions frozen at {plan['frozen_jst']}")


if __name__=="__main__":
    main()
