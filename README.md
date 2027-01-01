# 日本株の市場データ更新とペーパー運用

このリポジトリの main が市場更新と仮想売買の実行元です。[市場コード](src/japan_swing_market/)と[ペーパー配信ツリー](paper/)を分けています。証券発注は行いません。[研究用の公開コード](https://github.com/seikoubon/japan-swing-ai-research)は別環境です。契約データ、補助入力、注文、確定台帳、本人用日誌は非公開です。

## 毎日の流れ（日本時間）

Cloudflare Worker が main に workflow_dispatch を送ります。[市場](.github/workflows/data.yml)と[ペーパー](.github/workflows/paper-overnight.yml)に独立した GitHub cron はありません。下表は予定です。Actions の作成時刻、ランナー開始、受領、台帳確定、表示は個別に確認します。

|曜日|起動・処理|判断と依存先|
|---|---|---|
|日〜金|19:30 市場|当日まで。営業暦、日足、財務速報、訂正、開示等を確認し夜版を生成。営業日の同一世代に JPX 情報を対応付ける|
|毎日|20:00 夜間|当日の成立・決済を確認。正式暦で次の営業日を求め、口座別に確定または保留。台帳保存後に本人用日誌へ送信|
|月〜金|20:45 起動、20:55 補完枠|起動後に時刻を待つ。完了・入力版・送信状態を照合し、未処理や訂正、送信待ちを確認。完了時は省略可能|
|月〜土|04:00 市場|前暦日まで。オプション、財務確報・訂正等。条件を満たす金曜分の比較には既取得の財務資料を使用|
|月〜土|07:45 起動、07:55 締め補完|前日分の締め残しを対象にする。完了確認だけで早く終わる場合あり|
|月〜土|08:20 準備、08:30 正式判定|決算関連の朝入力と共通余力を確認。08:54 は未完時の再試行枠。朝判定は09:00未満。確定済みの夜注文は保持|

[処理窓と休場判定](paper/japan-swing-ai-research/scripts/paper_schedule.py)・[待機と送信](paper/japan-swing-ai-research/paper_cloud/hosted_sessions.py)。休日にも起動します。前後の営業日、入力、処理済み記録により省略可否が変わります。起動成功だけで対象日の全処理完了とは判断できません。市場は待機・実行中や枠の直前に成功済みの処理を確認し、Actions 側でも単一 writer に制限します。ペーパー本番も同一グループで直列化し、確定キーを照合します。取得処理 daily は試行ごとに作業先を分けて最大3回、間隔45秒。読取確認 incremental-probe は1回で本番認証を要します。

## 市場の正本と研究用の復元

[J-Quants V2](https://jpx-jquants.com/ja/spec/release) は https://api.jquants.com/v2 に x-api-key を付け、署名付きダウンロードには渡しません。旧トークン交換は不要です。[プラン別提供範囲](https://jpx-jquants.com/ja)は Standard で過去10年・通常120件/分が目安。各系列の開始日、配信時刻、個別制限と実際の契約を確認します。分足等の追加契約は前提にしません。

|[系列名とAPIの対応](src/japan_swing_market/catalog.py)|用途|
|---|---|
|master, prices, financials, calendar, indices, earnings_dates, valuation|正本とペーパー用の7系列|
|margin, short_ratio, short_sales, margin_alert, investor_types, options_225|正本のみ。合計13系列|

- 初期構築は契約期間の Bulk と通常 API を使う別作業です。現行 [runner](src/japan_swing_market/runner.py) は既設の正本が必要です。PC交換時は固定世代から復元します。空の保存先へ daily を向けないでください。
- [日次更新](src/japan_swing_market/daily_update.py)では /bulk/list の指紋を比較し /bulk/get で差分・訂正を入手。日付指定の通常 API で財務・評価等を補います。Raw は不変、Clean は月別。対象月、照合先、必要な隔離記録を復元し、変更実体だけを保存します。変更がなければメタデータ確認で終わる場合があります。
- [品質検査](src/japan_swing_market/quality.py)では主キー、対象日、必須系列の網羅、価格・マスター等を確認。財務の対象期間が開示より後という単独違反は理由・行ハッシュ付きで隔離し、正本原文を残します。署名不一致等は要調査です。前回の検証成功から[加工済み7日、原本28日](src/japan_swing_market/integrity.py)を別々に計算します。周期監査、初期移行・検査規則変更、隔離比較では全期間の加工物等を復元し得ます。Raw の全検査は別判定です。
- [受領・訂正履歴](src/japan_swing_market/vintage.py)と提供者の公表時刻、保存時刻を区別します。未受領の中間版や旧観測時刻から初報を推定しません。財務の夜速報を朝の確報で遡及置換しません。
- 非公開R2の latest.json を固定し、[snapshots と blobs](src/japan_swing_market/storage.py)を SHA-256 で照合します。親、history、対象月と品質結果を確認後、条件付きで最新版を更新します。朝夜それぞれの paper-market のポインターから専用 manifest の SHA を検証し、その中の市場 SHA と schema を照合します。両者のハッシュは別です。
- [ペーパー転送用の列](src/japan_swing_market/paper_columns.py)は valuation が Date・Code・MktCap・PBR、2023年12月以前の prices・master は _row_hash を省略可能です。ExRT、AdjFactor、旧時価総額の出所は維持します。2024年以降の両系列は全列を保持。軽量版を全列研究の入力に転用しません。長い準備期間が必要な戦略もあります。

### 時価総額

[日足の MktCap](https://jpx-jquants.com/ja/spec/eq-bars-daily) は **2026年12月28日に提供終了**。自己株式を含む旧値は過去研究の再現用に保全します。再取得で同日・同コードの旧値が欠ければ保存済みの値と出所を維持し、旧値を持つキー自体の消失は更新を止めます。[valuation](https://jpx-jquants.com/ja/spec/eq-valuation) の MktCap は自己株式を除く別定義です。[研究ビュー](src/japan_swing_market/market_cap.py)は百万円から円へ換算して market_cap_listed_yen と market_cap_net_yen を分離します。同日・同コードだけを結合し、相互代用や別日補完は行いません。valuation_degraded の場合は当該日を再取得待ちとし、他の検証済み系列だけ先に進む場合があります。必要な新規判断は保留し、既存決済は別に確認します。

## 翌営業日と取引条件

- [JPX取引条件](src/japan_swing_market/jpx_terms.py)は営業日当日19:30以上20:00未満に開始した更新で、夜版と同じ市場世代に保存します。配当落ち・権利落ち、制限値幅拡大・変更、停止・再開、関連発表と分割資料を区別します。発表・取得日と権利落ち日・適用日・停止時刻を分けます。[空売り価格規制、日証金の規制・逆日歩](src/japan_swing_market/disclosure_index.py)だけでは現物の停止を判定できません。
- 取得済みの該当なし（empty）と未取得・failed は別です。市場処理が成功しても同世代の資料が欠ける場合があります。必要な倍率、単元、基準値や再開を立証できない新規注文は保留。新しい業種比較と、[既存の一部の買いを止める処理](paper/japan-swing-ai-research/scripts/paper_conditions.py)では適用範囲が異なります。基本8と Alpha 2口座は既知の数量前提変更に対応します。既存全口座の数量計算を置き換えてはいません。
- 新規戦略は正式取引暦で前営業日の夜に順位・数量・拘束・決済予定を固定します。金曜休場時に営業金曜限定の判定を木曜へ移しません。休日開示を前暦日まで受ける例外、朝の決算確認、寄付結果に依存する引け注文は確定条件を別管理します。成立確認で再選定・重複発注を行わず、分割等は根拠照合後に建玉を調整し、端株や不明点は保留します。
- [業種比較](paper/japan-swing-ai-research/scripts/sector_session.py)では未成立の買いを朝に出し直しません。期限の売りが成立しなければ持越し。実単元と内部比較は[日誌変換](paper/japan-swing-ai-research/scripts/sector_journal.py)で区別します。日足による仮想成立と実約定は区別します。

## 合成試験と反映

Git と Python 3.12、uv を用意し、新規フォルダで実行します。PowerShell と Linux で共通です。試験に本番の鍵は不要です。

~~~sh
git -c core.autocrlf=false clone https://github.com/seikoubon/japan-swing-market-data.git
cd japan-swing-market-data
uv sync --locked --extra dev
uv run --no-sync pytest -q
uv run --no-sync ruff check src tests
~~~

[CI](.github/workflows/ci.yml) は市場の合成試験と静的検査です。市場は Ubuntu、uv 0.13.6、ルートのロックで運用し、開示索引の別ジョブは固定版 boto3 を直接導入します。ペーパーは Windows、Python 3.12.10、uv 0.13.8、[専用ロック](.github/paper-deps/uv.lock)を使い、verify のみ replay グループを追加します。保護環境 market-data の Secrets と実行許可を分離します。認証名と実行条件は各 workflow を参照。試験のために writer や live を有効化しないでください。

1. [開発方針](AGENTS.md)を確認し、変更対象だけを隔離して検査。ペーパー変更時は必要列・準備期間・利用時点・権利処理・日誌説明を確認し、同一入力で全口座の旧新、未成立、二重実行、休場越し、障害復旧を照合します。
2. [起動検査](.github/paper_runner.py)は所有者・main・イベントと実行 SHA の一致を確認し、HEAD:paper と起動4ファイルを[検証値](.github/paper-verified.json)に照合します。main 全体を特定の過去 SHA に固定する仕組みではありません。実行部分変更時は検証済みの組で反映します。ルート文書は照合対象外です。[非公開入力](paper/resources.py)は PAPER_DATA_PIN_V1 に対応する索引と個別実体を検証します。旧プログラムZIPは復旧資料として保持し、配信には使いません。
3. 競合のない時間に検査済み変更を反映し、Git の読戻し、CI、次の通常実行の SHA・市場世代・処理済みキー・台帳・日誌受領を順に確認します。CI は本番検収を兼ねません。

## 障害・PC交換

最初に Actions の対象日・実行中ジョブ・最後の成功版を確認し、朝夜の入力世代、条件資料、台帳の確定・未送信状態を読取専用で照合します。欠測を候補ゼロにしません。自動補完後も欠ける場合や不一致時に手動調査します。応答喪失時は送信先の受領を確認してから再送要否を判断します。

PC交換時は本人認証を再構成し、最後に検証したコミットを空の領域に取得。上記試験と固定値の照合後、必要な非公開世代だけを別領域に戻し、ハッシュ・時点・建玉・余力・注文・送信状態を照合します。同一R2内の世代は独立バックアップを兼ねません。切り戻しは確定記録と原本を保持し、互換性を隔離検証した旧コード・ロック・起動検査を一組で差戻し、CI と読戻しを行います。旧版から本番の最新版へ書き戻さないでください。
