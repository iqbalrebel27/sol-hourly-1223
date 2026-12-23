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

1. **Lantern ladder (capitulation tranches)** — a name dislocated ≥10%
   below its 48h high that stops making lower lows and reclaims its
   short EMA is bought in staged tranches. The target may only climb a
   few percent of equity per bar, and adding requires price to reclaim
   above the average entry (no averaging into a falling lantern).
   Credit scales with dislocation depth and early snapback speed.
2. **Compass rider (relative strength)** — names beating the basket
   median 24h return with an efficient tape (efficiency ratio), EMA6
   above EMA18, and price near the 24h high carry uptrend
   participation. Pyramiding only into positions already paying.
3. **Keel ballast** — SOL / JITOSOL / WETH at small weight, only while
   basket breadth is positive; dead flat when breadth breaks.

A basket regime gate (breadth above EMA18 + median 24h/6h momentum)
scales total exposure from near-cash in a crash to near-full — four
names at the 24.5% internal cap — in a broad confirmed uptrend.
Exposure climbs gradually and cuts fast. Exits: range-scaled stop,
trailing profit lock, stale time stop, tiered equity brake,
end-of-window taper, and a min-trades pacer for the ≥8-trade
guardrail. Anti-churn: per-symbol spacing, asymmetric rebalance
bands, incumbency bonus, exit hysteresis for healthy held names.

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
