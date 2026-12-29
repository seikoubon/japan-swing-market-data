"""Common consumer of a pinned Paper Market schema. Standard library only."""
from datetime import date
import json
import re
from pathlib import Path

FILE = Path(__file__).resolve().with_name("schema.json")
DATE = re.compile(r"(?:19|20)[0-9]{2}-(?:0[1-9]|1[012])\Z")
KEY = re.compile(r"clean/([a-z0-9_]+)/([0-9]{4}-[0-9]{2})\.parquet\Z")
SHA = re.compile(r"[0-9a-f]{64}\Z")
PROFILES = ("overnight","late-close","morning","calendar_only")

class Pending(ValueError):
    """The registration or the selected generation must be fixed before execution."""


def earliest(a, b):
    return "all" if "all" in (a,b) else min(a,b)


def aggregate(declarations):
    if not declarations:
        raise Pending("現役口座の登録がありません")
    result={}
    seen=set()
    for row in declarations:
        key=row["account"]
        if not key or key in seen:
            raise Pending("口座名が重複または空欄")
        seen.add(key)
        if (not row["datasets"] and not row.get("manual")) or not row["cutoff"] or not row["on_missing"]:
            raise Pending("入力条件未登録 "+key)
        for dataset,rule in row["datasets"].items():
            if not re.fullmatch("[a-z0-9_]+",dataset) or not rule["columns"] or not rule["required"]:
                raise Pending("列・必須区分未定義 "+key)
            first=rule["min_month"]
            morning=rule["min_morning"]
            if any(v!="all" and not DATE.fullmatch(v) for v in (first,morning)):
                raise Pending("開始月が不正 "+key)
            if earliest(first,morning)!=first:
                raise Pending("朝よりも共通部分が短い "+key)
            info=result.setdefault(dataset,dict(months="all",columns="*",required=True,
                                                min_month=first,min_morning=morning))
            info["min_month"]=earliest(first,info["min_month"])
            info["min_morning"]=earliest(morning,info["min_morning"])
    for dataset,info in result.items():
        if info["min_month"]!="all":
            info["start"]=info["min_month"]
    return dict(sorted(result.items()))


def validate(schema, active=None):
    if schema.get("version")!=1 or schema["datasets"]!=aggregate(schema["declarations"]):
        raise Pending("市場データの宣言と対象ファイルが不一致")
    names=sorted(r["account"] for r in schema["declarations"])
    if sorted(schema["strategies"])!=names or active is not None and sorted(active)!=names:
        raise Pending("未登録のペーパー口座があります")
    return schema


def load():
    return validate(json.loads(FILE.read_bytes()))


def required(files,mode="overnight", *,schema=None,active=None,through=None):
    """Normal morning only after the prior evening has been fully confirmed."""
    if mode not in PROFILES:
        raise Pending("未登録の時間帯")
    spec=validate(load() if schema is None else schema,active)
    groups=spec["datasets"]
    if mode=="calendar_only":
        groups={"calendar":groups["calendar"]}
    first="min_morning" if mode=="morning" else "min_month"
    result={}
    if mode!="calendar_only":
        result["state.json"]=files.get("state.json")
    observed={g:set() for g in groups}
    for path,digest in files.items():
        match=KEY.fullmatch(path)
        if not match:
            continue
        group,month=match.groups()
        if group not in groups:
            continue
        start=groups[group][first]
        if start!="all" and month<start:
            continue
        if not DATE.fullmatch(month):
            raise Pending("月次ファイルの日付不正")
        observed[group].add(month)
        result[path]=digest
    if any(not isinstance(d,str) or not SHA.fullmatch(d) for d in result.values()):
        raise Pending("市場ファイルのSHAが欠損または不正")
    # "through" denotes a *completed exchange session*. On a calendar month
    # boundary its month need not equal that of the automation's wall clock.
    session_month=date.fromisoformat(through).isoformat()[:7] if through is not None else ""
    market_groups={"prices","master","indices","valuation"}
    newest=max((max(v) for g,v in observed.items() if g in market_groups and v),default="")
    for g,months in observed.items():
        start=groups[g][first]
        base="2016-11" if start=="all" else start
        if not months or min(months)>base:
            raise Pending("市場履歴の先頭が不足 "+g)
        end=max(months)
        if g in market_groups|{"calendar"} and end<max(newest,session_month):
            raise Pending("取引の対象月が不足 "+g)
        if any(not ("%04d-%02d"%(year,month) in months) for year in range(int(base[:4]),int(end[:4])+1)
               for month in range(1,13) if base<="%04d-%02d"%(year,month)<=end):
            raise Pending("市場履歴の月が欠損 "+g)
    return result


def verify_access(account,dataset,month,columns, *,schema=None):
    spec=validate(load() if schema is None else schema)
    config=next((r for r in spec["declarations"] if r["account"]==account),{})
    rule=config.get("datasets",{}).get(dataset)
    if not rule or not DATE.fullmatch(month):
        raise Pending("未登録の参照先 "+str(account)+" "+str(dataset))
    if (rule["min_month"]!="all" and month<rule["min_month"]) or set(columns)-set(rule["columns"]):
        raise Pending("宣言範囲を超える参照 "+str(account)+" "+str(dataset))
    return True


def literal_fields(raw):
    import ast
    rows=ast.parse(raw.decode("utf-8-sig")).body
    result={}
    for x in rows:
        if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name):
            try:result[x.targets[0].id]=ast.literal_eval(x.value)
            except ValueError:pass
    return result


def registrations(reader):
    import ast
    def source(key):return literal_fields(reader('scripts/paper_'+key+'.py'))
    def registration(name):return json.loads(reader('output/paper-'+name))
    raw=reader('journal/export.py')
    j=literal_fields(raw)
    groups={}
    def add(k,names):
        for name in names:
            if name in groups:raise Pending('二重登録 '+name)
            groups[name]=k
    basic=registration('basic-pairs/account.json')['accounts']
    if set(basic)!=set(j['PAIRS']):raise Pending('配信と台帳の名称不一致')
    add('基本',basic)
    add('実用',registration('practical/accounts.json')['accounts'])
    rotate=registration('rotation/accounts.json')['accounts']
    for name in rotate:add('回転実用' if name.endswith('original') else '回転株式',[name])
    add('旧共用',[registration('legacy-shared/account.json')['id']])
    add('日中',set(j['HOLDOUT'])-set(j['RETIRED']))
    add('決算',j['EARNINGS'].values())
    swing=next(x for x in ast.parse(raw).body if isinstance(x,ast.Assign) and
               isinstance(x.targets[0],ast.Name) and x.targets[0].id=="GROUPS")
    if {ast.literal_eval(k) for k in swing.value.keys}!={"寄り引け","基本戦略","決算前買い比較","その他スイング"}:
        raise Pending('日誌のグループに登録外の変更')
    journal=ast.parse(reader('scripts/paper_practical_journal.py'))
    dynamic={t.func.id for t in ast.walk(journal) if isinstance(t,ast.Call) and
             isinstance(t.func,ast.Name) and t.func.id.startswith('append_')}
    if dynamic!={'append_rotation','append_shared','append_pbr','append_buyback','append_taiwan','append_alpha'}:
        raise Pending('日誌の現役追加経路が変更')
    names=next(ast.literal_eval(v) for k,v in zip(swing.value.keys,swing.value.values)
               if ast.literal_eval(k)=="その他スイング")
    add('IDR',[source('idr26_sources')['KEY']])
    add('S2',[source('s2_d')['KEY']])
    add('手動',[n for n in names if n not in groups and n not in j['RETIRED']])
    add('ETF',[source('topix_friday')['KEY']])
    add('Alpha',source('alpha')['NAMES'])
    for group,src in [('保護','buyback_end'),('台湾','taiwan'),('低PBR','pbr_action')]:
        add(group,[source(src)['NAME']])
    if not isinstance(registration('pbr-action/2026-12-14/plan.json').get('last_event'),dict):
        raise Pending('低PBR初回全履歴の引継ぎデータ不足')
    return groups


def active(root):
    """Read deployment registrations only, with no access to position or return records."""
    root=Path(root)
    def read(path):
        base=root.parent if path.startswith('journal/') else root
        return (base/path).read_bytes()
    return sorted(registrations(read))
