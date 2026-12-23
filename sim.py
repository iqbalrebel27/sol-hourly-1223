#!/usr/bin/env python3
"""Local harness replica + multi-regime QA for Lantern Ladder (main.py).

Mirrors the bars-replay/v1 WIRE format: hello capital as
{"quote_units", "quote_scale"}, symbol price_scale/qty_scale as
decimal exponents, warmup_bars as a list of bar dicts, batch account
as cash_quote_units/equity_quote_units with positions a list of
{qty, cost_quote_units}, and order qty/notional_quote_units as
strings. 1-bar latency (fill at next open), 5bps slippage, 10bps fee,
25%/name cap, 16 orders/bar, 10 positions, long-only, $10,000
capital, min notional $1, final flatten. Benchmark: equal-weight
buy-and-hold bought at first open, sold at last close, same costs.
Regimes are synthetic causal paths (the real final window does not
exist yet); several seeds per regime. Also: direct ./main.py
entrypoint test, alternative account-field spellings, and malformed
bars must still produce probe trades.
"""
import json
import math
import random
import subprocess
import sys

SYMBOLS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
START = {"FARTCOIN": 0.9, "JITOSOL": 165.0, "POPCAT": 0.55, "RAY": 2.4,
         "SOL": 132.0, "WETH": 3350.0, "WIF": 1.1}
VOL = {"FARTCOIN": 0.030, "JITOSOL": 0.012, "POPCAT": 0.028, "RAY": 0.022,
       "SOL": 0.014, "WETH": 0.011, "WIF": 0.026}
PRICE_SCALE = 1_000_000   # internal multiplier
QTY_SCALE = 1_000_000
SCALE_EXP = 6             # wire price_scale/qty_scale/quote_scale
CAPITAL = 10_000 * 1_000_000  # micro-USDC
WARMUP = 72
BARS = 72
FEE = 0.0010
SLIP = 0.0005


def gen_path(regime, seed):
    rng = random.Random("%s-%d" % (regime, seed))
    total = WARMUP + BARS
    # basket drift schedule per regime (per-bar log drift, warmup first)
    def drift(t):
        x = t - WARMUP  # trading bar index, negative in warmup
        if regime == "uptrend":
            return 0.0045 if x >= 0 else 0.001
        if regime == "downtrend":
            return -0.0045 if x >= 0 else -0.001
        if regime == "crash-recovery":
            if x < 0: return 0.0005
            return -0.016 if x < 18 else (0.009 if x < 48 else 0.003)
        if regime == "vshape":
            if x < 0: return 0.0
            return -0.011 if x < 24 else 0.011
        if regime == "melt-dump":
            if x < 0: return 0.001
            return 0.010 if x < 36 else -0.012
        if regime == "flat":
            return 0.0
        if regime == "chop":
            return 0.006 * math.sin((x if x >= 0 else 0) / 5.0) if x >= 0 else 0.0
        raise ValueError(regime)
    prices = {s: [START[s]] for s in SYMBOLS}
    beta = {s: rng.uniform(0.7, 1.5) for s in SYMBOLS}
    alpha = {s: rng.uniform(-0.0012, 0.0012) for s in SYMBOLS}
    for t in range(1, total):
        shock = rng.gauss(0, 0.008)
        for s in SYMBOLS:
            r = drift(t) * beta[s] + alpha[s] + shock * beta[s] \
                + rng.gauss(0, VOL[s])
            prices[s].append(prices[s][-1] * math.exp(r))
    bars = []
    for t in range(total):
        row = {}
        for s in SYMBOLS:
            c = prices[s][t]
            o = prices[s][t - 1] if t > 0 else c
            h = max(o, c) * (1 + abs(rng.gauss(0, VOL[s] * 0.4)))
            l = min(o, c) * (1 - abs(rng.gauss(0, VOL[s] * 0.4)))
            row[s] = (o, h, l, c)
        bars.append(row)
    return bars


def calm_path(drift, vol, seed=1):
    """Low-volatility tape: quiet flat / slow bleed / slow grind up.

    The main regimes use 1.1-3.0% hourly vol; a real quiet 72h window
    can be far calmer, which is exactly where strict credit thresholds
    could starve a bot of trades. drift applies to trading bars only.
    """
    rng = random.Random("calm-%s-%s-%d" % (drift, vol, seed))
    total = WARMUP + BARS
    prices = {s: [START[s]] for s in SYMBOLS}
    for t in range(1, total):
        shock = rng.gauss(0, vol * 0.5)
        for s in SYMBOLS:
            r = (drift if t >= WARMUP else 0.0) + shock + rng.gauss(0, vol)
            prices[s].append(prices[s][-1] * math.exp(r))
    bars = []
    for t in range(total):
        row = {}
        for s in SYMBOLS:
            c = prices[s][t]
            o = prices[s][t - 1] if t > 0 else c
            row[s] = (o, max(o, c) * 1.001, min(o, c) * 0.999, c)
        bars.append(row)
    return bars


def run_bot(bars, reject_first=False, seq_offset=0, seq_timestamp=False):
    proc = subprocess.Popen([sys.executable, "main.py"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    log = []

    def send(msg):
        line = json.dumps(msg, separators=(",", ":"))
        log.append(("in", line))
        proc.stdin.write(line + "\n")
        proc.stdin.flush()

    warmup = []
    for wt in range(WARMUP):
        for s in SYMBOLS:
            o, h, l, c = bars[wt][s]
            warmup.append({"symbol": s, "o": int(o * PRICE_SCALE),
                           "h": int(h * PRICE_SCALE),
                           "l": int(l * PRICE_SCALE),
                           "c": int(c * PRICE_SCALE)})
    send({"type": "hello",
          "symbols": [{"symbol": s, "price_scale": SCALE_EXP,
                       "qty_scale": SCALE_EXP} for s in SYMBOLS],
          "capital": {"quote_units": str(CAPITAL),
                      "quote_scale": SCALE_EXP},
          "fees": {"min_notional_quote_units": "1000000"},
          "warmup_bars": warmup})
    cash = float(CAPITAL)
    pos = {}          # symbol -> [qty_units, avg_price_real]
    pending = []
    fills = []
    trades = 0
    equity_curve = []
    rejected_once = False

    def equity_at(t):
        eq = cash
        for s, (q, _avg) in pos.items():
            eq += (q / QTY_SCALE) * bars[t][s][3] * 1_000_000
        return eq

    for seq in range(BARS):
        t = WARMUP + seq
        # execute pending orders at this bar's open
        fills = []
        for od in pending:
            s = od["symbol"]
            open_px = bars[t][s][0]
            if reject_first and not rejected_once:
                rejected_once = True
                fills.append({"client_id": od["client_id"], "symbol": s,
                              "side": od["side"], "status": "rejected",
                              "qty": "0", "price": "0"})
                continue
            if od["side"] == "buy":
                px = open_px * (1 + SLIP)
                notional = float(od["notional_quote_units"])
                if notional > cash or notional < 1_000_000:
                    fills.append({"client_id": od["client_id"], "symbol": s,
                                  "side": "buy", "status": "rejected",
                                  "qty": "0", "price": "0"})
                    continue
                fee = notional * FEE
                qty = (notional - fee) / (px * 1_000_000) * QTY_SCALE
                cash -= notional
                old_q, old_avg = pos.get(s, (0.0, 0.0))
                new_q = old_q + qty
                pos[s] = [new_q, (old_q * old_avg + qty * px) / new_q]
                trades += 1
                fills.append({"client_id": od["client_id"], "symbol": s,
                              "side": "buy", "status": "filled",
                              "qty": str(int(qty)), "price": str(int(px * PRICE_SCALE)),
                              "notional_quote_units": str(int(notional)) if od["side"]=="buy" else str(int(proceeds))})
            else:
                px = open_px * (1 - SLIP)
                have = pos.get(s, (0.0, 0.0))[0]
                qty = min(float(od["qty"]), have)
                if qty <= 0:
                    fills.append({"client_id": od["client_id"], "symbol": s,
                                  "side": "sell", "status": "rejected",
                                  "qty": "0", "price": "0"})
                    continue
                proceeds = (qty / QTY_SCALE) * px * 1_000_000
                cash += proceeds * (1 - FEE)
                pos[s][0] -= qty
                if pos[s][0] <= 1e-6:
                    del pos[s]
                trades += 1
                fills.append({"client_id": od["client_id"], "symbol": s,
                              "side": "sell", "status": "filled",
                              "qty": str(int(qty)), "price": str(int(px * PRICE_SCALE)),
                              "notional_quote_units": str(int(notional)) if od["side"]=="buy" else str(int(proceeds))})
        pending = []
        batch_bars = []
        for s in SYMBOLS:
            o, h, l, c = bars[t][s]
            batch_bars.append({"symbol": s, "o": int(o * PRICE_SCALE),
                               "h": int(h * PRICE_SCALE),
                               "l": int(l * PRICE_SCALE),
                               "c": int(c * PRICE_SCALE)})
        eq = equity_at(t)
        equity_curve.append(eq)
        wire_seq = (1767225600 + seq * 3600) if seq_timestamp else seq + seq_offset
        send({"type": "batch", "seq": wire_seq, "bars": batch_bars,
              "fills": fills,
              "account": {"cash_quote_units": str(int(cash)),
                          "equity_quote_units": str(int(eq)),
                          "positions": [
                              {"symbol": s, "qty": str(int(q)),
                               "cost_quote_units": str(int(
                                   (q / QTY_SCALE) * avg * 1_000_000))}
                              for s, (q, avg) in sorted(pos.items())]}})
        line = proc.stdout.readline()
        log.append(("out", line.strip()))
        reply = json.loads(line)
        assert reply["type"] == "reply" and reply["seq"] == wire_seq, reply
        orders = reply["orders"]
        assert len(orders) <= 10, orders  # internal cap (harness: 16)
        buy_total = 0
        for od in orders:
            assert od["symbol"] in SYMBOLS, od
            assert od["max_slippage_bps"] <= 100, od
            if od["side"] == "buy":
                assert isinstance(od["notional_quote_units"], str), od
                notional = int(od["notional_quote_units"])
                assert notional >= 1_000_000, od
                # per-name cap: a single buy never exceeds 24.5% of equity
                assert notional <= 0.245 * eq + 1, od
                buy_total += notional
            else:
                assert isinstance(od["qty"], str) and int(od["qty"]) > 0, od
        assert buy_total <= cash + 1, (buy_total, cash)
        pending = orders
    # final flatten at last close
    t = WARMUP + BARS - 1
    for s, (q, _avg) in list(pos.items()):
        px = bars[t][s][3] * (1 - SLIP)
        cash += (q / QTY_SCALE) * px * 1_000_000 * (1 - FEE)
        trades += 1
    pos.clear()
    equity_curve.append(cash)
    send({"type": "done"})
    proc.stdin.close()
    rc = proc.wait(timeout=10)
    assert rc == 0, rc
    pnl = (cash - CAPITAL) / 1_000_000
    peak, maxdd = 0.0, 0.0
    for e in equity_curve:
        peak = max(peak, e)
        maxdd = max(maxdd, 1 - e / peak if peak else 0)
    return {"pnl": pnl, "trades": trades, "maxdd": maxdd,
            "log": "\n".join("%s %s" % kv for kv in log)}


def buy_hold(bars):
    per = CAPITAL / len(SYMBOLS)
    total = 0.0
    for s in SYMBOLS:
        px_in = bars[WARMUP][s][0] * (1 + SLIP)
        qty = (per * (1 - FEE)) / (px_in * 1_000_000)
        px_out = bars[WARMUP + BARS - 1][s][3] * (1 - SLIP)
        total += qty * px_out * 1_000_000 * (1 - FEE)
    return (total - CAPITAL) / 1_000_000


def edge_tests():
    cases = [
        # batch without hello, empty bars
        ['{"type":"batch","seq":0,"bars":[],"fills":[],"account":{"cash":0,"equity":0,"positions":{}}}',
         '{"type":"done"}'],
        # hello then malformed / missing symbols, weird types
        ['{"type":"hello","symbols":[{"symbol":"SOL","price_scale":1000000,"qty_scale":1000000}],"capital":10000000000,"warmup_bars":72}',
         '{"type":"batch","seq":0,"bars":[{"symbol":"SOL","o":"x","h":null,"l":1,"c":-5},{"nope":1},42],"fills":"junk","account":{"cash":"5","equity":10000000000,"positions":{"SOL":{"qty":"3","avg_price":null}}}}',
         '{"type":"batch","seq":"bad","bars":null,"account":null}',
         'not json at all',
         '{"type":"batch","seq":2,"bars":[{"symbol":"SOL","o":130000000,"h":131000000,"l":129000000,"c":130500000}],"fills":[],"account":{"cash":10000000000,"equity":10000000000,"positions":{}}}',
         '{"type":"done"}'],
        # zero equity throughout
        ['{"type":"hello","symbols":["SOL","WETH"],"capital":10000,"warmup_bars":0}',
         '{"type":"batch","seq":0,"bars":[{"symbol":"SOL","o":130,"h":131,"l":129,"c":130}],"fills":[],"account":{"cash":0,"equity":0,"positions":{}}}',
         '{"type":"done"}'],
        # immediate done
        ['{"type":"done"}'],
        # empty input
        [],
    ]
    ok = 0
    for lines in cases:
        proc = subprocess.run([sys.executable, "main.py"],
                              input="\n".join(lines) + ("\n" if lines else ""),
                              capture_output=True, text=True, timeout=10)
        assert proc.returncode == 0, (lines, proc.stderr)
        for out_line in proc.stdout.strip().splitlines():
            msg = json.loads(out_line)
            assert msg["type"] == "reply" and isinstance(msg["orders"], list)
        ok += 1
    return ok, len(cases)


def protocol_tests():
    """Entrypoint + wire-format regressions (the zero-trades dev bug).

    1. ./main.py executes directly (shebang + executable mode) and
       replies validly to a wire-format hello+batch.
    2. Alternative account spellings (balance/nav, cash/equity) and
       a missing account (capital fallback) still produce a probe
       buy by internal bar 2 when fills are zero.
    3. Malformed/absent bars still produce that probe.
    """
    hello = {"type": "hello",
             "symbols": [{"symbol": s, "price_scale": 6, "qty_scale": 6}
                         for s in SYMBOLS],
             "capital": {"quote_units": str(CAPITAL), "quote_scale": 6},
             "fees": {"min_notional_quote_units": "1000000"},
             "warmup_bars": []}

    def run(lines, argv):
        proc = subprocess.run(argv, input="\n".join(
            json.dumps(x) if isinstance(x, dict) else x for x in lines) + "\n",
            capture_output=True, text=True, timeout=10)
        assert proc.returncode == 0, (argv, proc.stderr)
        return [json.loads(x) for x in proc.stdout.strip().splitlines()
                if x.strip()]

    def batches(account, bars):
        return [hello] + [
            {"type": "batch", "seq": i, "bars": bars, "fills": [],
             "account": account} for i in range(4)] + [{"type": "done"}]

    def probe_buy(replies):
        buys = [o for r in replies for o in r["orders"]
                if o["side"] == "buy"]
        assert buys, replies
        assert buys[0]["symbol"] == "SOL", buys
        assert isinstance(buys[0]["notional_quote_units"], str), buys
        assert int(buys[0]["notional_quote_units"]) >= 3_000_000, buys
        return buys[0]

    good_bars = [{"symbol": s, "o": "100000000", "h": "101000000",
                  "l": "99000000", "c": "100500000"} for s in SYMBOLS]
    wire_acct = {"cash_quote_units": str(CAPITAL),
                 "equity_quote_units": str(CAPITAL), "positions": []}
    # 1. direct entrypoint, exact wire format
    replies = run(batches(wire_acct, good_bars), ["./main.py"])
    assert len(replies) == 4 and all(r["type"] == "reply" for r in replies)
    probe_buy(replies)
    # 2. alternative account spellings + missing account
    for acct in ({"balance": CAPITAL, "nav": CAPITAL, "positions": []},
                 {"cash": CAPITAL, "equity": CAPITAL, "positions": {}},
                 {}, None):
        replies = run(batches(acct, good_bars),
                      [sys.executable, "main.py"])
        probe_buy(replies)
    # 3. malformed / absent bars, wire account
    for bars in ([{"symbol": "SOL", "c": "x"}, 42, None], [], None):
        replies = run(batches(wire_acct, bars),
                      [sys.executable, "main.py"])
        probe_buy(replies)
    return 8


def main():
    regimes = ["uptrend", "downtrend", "crash-recovery", "vshape",
               "melt-dump", "flat", "chop"]
    seeds = range(6)
    det_ok = det_tot = 0
    beat_tot = 0
    min_trades = 10 ** 9
    worst_dd = 0.0
    print("%-16s %6s %10s %10s %12s %7s" % ("regime", "beat", "avgPnL",
                                            "avgB&H", "trades mn-av-mx",
                                            "worstDD"))
    for regime in regimes:
        beat = 0
        pnls, bhs, trs, dds = [], [], [], []
        for seed in seeds:
            bars = gen_path(regime, seed)
            r1 = run_bot(bars)
            r2 = run_bot(bars)
            det_tot += 1
            det_ok += 1 if r1["log"] == r2["log"] else 0
            bh = buy_hold(bars)
            beat += 1 if r1["pnl"] > bh else 0
            pnls.append(r1["pnl"]); bhs.append(bh)
            trs.append(r1["trades"]); dds.append(r1["maxdd"])
            min_trades = min(min_trades, r1["trades"])
            worst_dd = max(worst_dd, r1["maxdd"])
        beat_tot += beat
        print("%-16s %4d/6 %10.1f %10.1f %4d-%4.0f-%-4d %6.1f%%" % (
            regime, beat, sum(pnls) / 6, sum(bhs) / 6, min(trs),
            sum(trs) / 6, max(trs), 100 * max(dds)))
    print("beat buy-and-hold %d/42" % beat_tot)
    bars = gen_path("crash-recovery", 99)
    rj1 = run_bot(bars, reject_first=True)
    rj2 = run_bot(bars, reject_first=True)
    print("reject-first: deterministic=%s trades=%d dd=%.1f%% pnl=%.1f" % (
        rj1["log"] == rj2["log"], rj1["trades"], 100 * rj1["maxdd"], rj1["pnl"]))
    # seq must be irrelevant to strategy time: warmup-offset and
    # timestamp seqs trade exactly like seq 0..71 (regression test for
    # the zero-trades dev failure, where raw-seq late/pacer logic
    # blocked every fresh buy when seq started at/after bar 66)
    for label, kw in [("seq+168", {"seq_offset": 168}),
                      ("seq+1000", {"seq_offset": 1000}),
                      ("seq=timestamp", {"seq_timestamp": True})]:
        r = run_bot(gen_path("crash-recovery", 0), **kw)
        print("%-14s trades=%d dd=%.1f%% pnl=%.1f" % (
            label, r["trades"], 100 * r["maxdd"], r["pnl"]))
        assert r["trades"] >= 12, (label, r)
    # calm low-vol tapes: min-trades guardrail must hold even when no
    # sleeve credit is dramatic (flat, slow bleed, slow grind)
    for label, drift, vol in [("calm-flat", 0.0, 0.003),
                              ("calm-down", -0.001, 0.003),
                              ("calm-bleed", -0.002, 0.002),
                              ("calm-up", 0.001, 0.003)]:
        trs, dds, pnls = [], [], []
        for seed in range(4):
            r = run_bot(calm_path(drift, vol, seed))
            trs.append(r["trades"]); dds.append(r["maxdd"]); pnls.append(r["pnl"])
        print("%-14s min_trades=%d worst_dd=%.1f%% avg_pnl=%.1f" % (
            label, min(trs), 100 * max(dds), sum(pnls) / len(pnls)))
        assert min(trs) >= 12, (label, trs)
        assert max(dds) <= 0.25, (label, dds)
    e_ok, e_tot = edge_tests()
    p_ok = protocol_tests()
    print("determinism %d/%d  min_trades %d  worst_dd %.1f%%  edge %d/%d  "
          "protocol %d/%d" % (
              det_ok, det_tot, min_trades, 100 * worst_dd, e_ok, e_tot,
              p_ok, p_ok))


if __name__ == "__main__":
    main()
