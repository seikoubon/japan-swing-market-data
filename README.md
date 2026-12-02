# J-Quants market data updater

Market data checks the trading calendar and compares the J-Quants V2 bulk catalog for 13 datasets, including Nikkei 225 options. It resumes from the existing private R2 snapshot, applies new or corrected source files, validates coverage and row quality, and publishes through a conditional manifest write.

An external Cloudflare scheduler is configured to dispatch `Market data / daily` at 19:30 JST on weekdays and at 04:00 JST from Tuesday through Saturday. The early slot checks for the published options and confirmed financial statements summary. Check the job conclusion and execution time in the [workflow history](https://github.com/seikoubon/japan-swing-market-data/actions/workflows/data.yml). The workflow can also be dispatched manually. Its default manual mode, `incremental-probe`, checks authentication, the trading date, the existing snapshot and the catalog in read-only mode.

Production credentials belong to the `market-data` GitHub environment for `main`. Set `MARKET_DATA_WRITER_ENABLED=true` only when this repository is the active writer. The production runner exposes fixed status fields in its log. The runner discards acquisition output and removes its private staging directory at exit.

## Market capitalization

J-Quants is scheduled to remove `MktCap` from the equity daily bars API on December 28, 2026.
Original API and Bulk objects keep their original units and contents. A refresh without a valid listed cap carries the archived value for the same date and code, with its original row hash and observation time. A refresh that omits an entire key with a stored listed cap fails before replacing that partition.

The `market_caps` research view exposes `market_cap_listed_yen` from bars and `market_cap_net_yen` from valuation. The valuation join uses the exact decision date and code. Missing market caps remain null. The two definitions are never substituted for each other.

If valuation is unavailable, the incremental job can publish verified core market data. The snapshot keeps affected valuation dates pending, and the runner reports `valuation_degraded`. Later daily runs still check the regular datasets and retry missing or recently failed valuation dates. Strategies that require net capitalization should skip new entries for unavailable dates and process existing exits normally.

Run the synthetic tests locally with `uv sync --locked --extra dev` and `uv run --no-sync pytest -q`.
