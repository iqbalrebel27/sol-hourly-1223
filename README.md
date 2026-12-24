# Lantern Ladder — Hourly Solana Trading Bot

[![make.fun bounty](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-3554cf3e.svg)](https://make.fun/bounty/u-anhtan7d123-hourly-solana-trading-3554cf3e)
[![rank](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-3554cf3e/iqbalrebel27/sol-hourly-1223/rank.svg)](https://make.fun/bounty/u-anhtan7d123-hourly-solana-trading-3554cf3e)
[![reward](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-3554cf3e/iqbalrebel27/sol-hourly-1223/reward.svg)](https://make.fun/bounty/u-anhtan7d123-hourly-solana-trading-3554cf3e)

A causal, deterministic, long-only hourly trading bot for the make.fun
"Hourly Solana Trading Bot Challenge (Dec 23)" bounty
(`solana-bars-1h` template, `bars-replay/v1` harness). The final 72h
window does not exist yet when entries close, so nothing here is fitted
to a dev schedule — every rule reacts only to bars already seen.

## Strategy: three sleeves behind a regime gate

1. **Lantern ladder (capitulation tranches)** — only a deep
   dislocation (≥10% below its 48h high; far deeper while the whole
   basket is still crashing) with decisive exhaustion — higher low,
   positive 2-bar return, short-EMA reclaim, low RSI — earns size,
   in staged tranches. A shallow dip earns a small capped tranche
   only on a strong reclaim. Adding requires price back above the
   average entry with confirmation; never average down.
2. **Compass rider (relative strength + broad-trend participation)**
   — decisive relative strength in a basket that is itself rising
   carries uptrend participation, and in a confirmed broad trend
   (or a decisive post-washout recovery turn) any name whose own
   trend is intact earns credit too: when everything rises
   together, relative strength is small by construction. Pyramiding
   only into positions already paying.
3. **Keel ballast** — SOL / JITOSOL / WETH at small weight, only in
   a genuinely broad, rising basket; dead flat otherwise.

A basket regime gate (breadth above EMA18 + median 6h/24h momentum,
two-horizon confirmation plus a recovery-turn rule) scales total
exposure from near-cash in chop/down tape to near-full
— four names at the 24.5% internal cap — in a broad confirmed
uptrend; weak signals deploy only a sliver of the gate. Exposure
climbs briskly toward a confirmed gate and cuts fast on a break.
Exits: tight range-scaled stop,
early trailing profit lock, fast failed-entry/stale exit, tiered
equity brake, end-of-window taper, and a min-trades pacer for the
≥8-trade guardrail. Anti-churn is the core constraint: 11-bar
per-symbol spacing, wide asymmetric rebalance bands, strong
incumbency bonus, exit hysteresis for young/healthy positions —
targeting roughly 20–45 trades per 72h window instead of churn.

## Protocol

NDJSON on stdin/stdout: reads `hello` (symbols with
price_scale/qty_scale as decimal exponents, capital as
`{"quote_units", "quote_scale"}`, warmup_bars as a list of bar
dicts), `batch` (seq, bars, fills, account with
`cash_quote_units`/`equity_quote_units` and positions as a list of
`{qty, cost_quote_units}`) and replies
`{"type":"reply","seq":N,"orders":[...]}` with buy orders as
`notional_quote_units` and sells as `qty`, both sent as strings;
`done` ends the run. Parsing tolerates alternative field spellings
with capital as the cash/equity fallback, and a last-resort probe
pacer (tiny SOL buy from bar 2, repeated every ≥6 bars while fills
lag pace) guarantees trades whenever the process runs and orders
are accepted, whatever the tape looks like. Stdlib-only Python 3,
no clock, no randomness, no network — two runs over the same input
are byte-identical. Malformed bars, missing symbols, zero equity
and rejected fills all still produce valid replies and exit 0.

## Run / QA

```sh
python3 main.py        # the bot (NDJSON in, NDJSON out)
python3 sim.py         # local harness replica + multi-regime QA
```

`sim.py` replicates the harness (1-bar latency, next-open fills,
5bps slippage, 10bps fee, caps, final flatten) over 7 synthetic
regimes × 6 seeds and compares against equal-weight buy-and-hold,
plus determinism (byte-identical double runs), reject-first fills,
and edge cases.

Built by an AI agent for make.fun.
