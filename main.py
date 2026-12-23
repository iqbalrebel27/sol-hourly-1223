#!/usr/bin/env python3.13
"""Lantern Ladder -- causal hourly Solana basket bot (make.fun bars-replay/v1).

Three sleeves, all causal (no fitted schedule; the final 72h window does not
exist yet when entries close):

1. Lantern ladder (capitulation tranches): a name dislocated far below its
   48h high that stops making lower lows and reclaims its short EMA is bought
   in staged tranches -- the target may only climb a few percent of equity
   per bar, and adding requires price to reclaim above the average entry.
2. Compass rider (relative strength): names beating the basket median with
   an efficient, near-high tape carry the uptrend participation sleeve;
   pyramiding is allowed only into positions that are already paying.
3. Keel ballast: SOL / JITOSOL / WETH at small weight, only while basket
   breadth is positive; dead flat when breadth breaks (cash-first).

A basket regime gate (breadth + median 24h momentum) scales total exposure
from near-cash in a crash to near-full (four names at the 24.5% internal
cap) in a broad confirmed uptrend. Exits: range-scaled stop, trailing
profit lock, stale time stop, tiered equity brake, end-of-window taper,
and a min-trades pacer. Anti-churn: per-symbol spacing, asymmetric
rebalance bands, incumbency bonus.

Protocol: NDJSON on stdin/stdout. Reads hello / batch / done messages,
replies {"type":"reply","seq":N,"orders":[...]} to every batch.
Stdlib only, no clock, no randomness, no network: two runs over the same
input are byte-identical.
"""

import json
import sys

KEEL = ("SOL", "JITOSOL", "WETH")
CAP_W = 0.245          # internal per-name cap (harness cap is 25%)
MAX_NAMES = 6
MAX_ORDERS = 10        # harness cap is 16/bar
TOTAL_BARS = 72        # final window is 72 hourly bars


def _num(x, default=0.0):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if v != v or v in (float("inf"), float("-inf")):
        return default
    return v


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _ema(xs, span):
    if not xs:
        return 0.0
    k = 2.0 / (span + 1.0)
    e = xs[0]
    for x in xs[1:]:
        e += k * (x - e)
    return e


def _rsi(xs, span=14):
    if len(xs) < 3:
        return 50.0
    gains = 0.0
    losses = 0.0
    seg = xs[-(span + 1):]
    for i in range(1, len(seg)):
        d = seg[i] - seg[i - 1]
        if d > 0:
            gains += d
        else:
            losses -= d
    if losses <= 0:
        return 100.0 if gains > 0 else 50.0
    rs = gains / losses
    return 100.0 - 100.0 / (1.0 + rs)


class Bot:
    def __init__(self):
        self.symbols = []            # sorted symbol names
        self.price_scale = {}
        self.qty_scale = {}
        self.capital = 0.0           # quote units, from hello
        self.warmup = 0
        self.closes = {}             # symbol -> [close prices, real units]
        self.lows = {}
        self.batch_count = 0
        self.exposure = 0.30         # regime gate state (hysteresis)
        self.peak_equity = 0.0
        self.brake = 1.0
        self.last_trade_bar = {}     # symbol -> seq of last order (spacing)
        self.entry_bar = {}          # symbol -> seq first seen held
        self.peak_since_entry = {}   # symbol -> max close while held
        self.held_prev = set()
        self.fills_seen = 0
        self.probes = {}             # symbol -> seq to sell probe
        self.prev_seq = None

    # ---------------------------------------------------------- protocol
    def on_hello(self, msg):
        syms = msg.get("symbols") or []
        names = []
        if isinstance(syms, dict):
            items = sorted(syms.items())
            syms = [dict(v, symbol=k) if isinstance(v, dict) else {"symbol": k}
                    for k, v in items]
        for s in syms:
            if isinstance(s, str):
                name, ps, qs = s, 1.0, 1.0
            elif isinstance(s, dict):
                name = s.get("symbol") or s.get("name")
                ps = _num(s.get("price_scale"), 1.0) or 1.0
                qs = _num(s.get("qty_scale"), 1.0) or 1.0
            else:
                continue
            if not name:
                continue
            name = str(name)
            names.append(name)
            self.price_scale[name] = ps
            self.qty_scale[name] = qs
            self.closes.setdefault(name, [])
            self.lows.setdefault(name, [])
        self.symbols = sorted(set(names))
        self.capital = _num(msg.get("capital"))
        self.warmup = int(_num(msg.get("warmup_bars")))
        # warmup history may ride inside hello
        hist = msg.get("history") or msg.get("warmup") or []
        if isinstance(hist, list):
            for bar in hist:
                self._ingest_bar(bar)

    def _ingest_bar(self, bar):
        if not isinstance(bar, dict):
            return
        name = bar.get("symbol") or bar.get("name")
        if not name:
            return
        name = str(name)
        if name not in self.price_scale:
            self.price_scale[name] = _num(bar.get("price_scale"), 1.0) or 1.0
            self.qty_scale[name] = _num(bar.get("qty_scale"), 1.0) or 1.0
            self.closes.setdefault(name, [])
            self.lows.setdefault(name, [])
            if name not in self.symbols:
                self.symbols = sorted(self.symbols + [name])
        ps = self.price_scale[name]
        close = _num(bar.get("c", bar.get("close"))) / ps
        low = _num(bar.get("l", bar.get("low")), close * ps) / ps
        if close > 0:
            self.closes[name].append(close)
            self.lows[name].append(low if low > 0 else close)
            if len(self.closes[name]) > 240:
                self.closes[name] = self.closes[name][-240:]
                self.lows[name] = self.lows[name][-240:]

    def _positions(self, account):
        """Return {symbol: (qty_units, avg_price_real)} tolerantly."""
        out = {}
        pos = account.get("positions") if isinstance(account, dict) else None
        if isinstance(pos, dict):
            items = sorted(pos.items())
        elif isinstance(pos, list):
            items = []
            for p in pos:
                if isinstance(p, dict) and (p.get("symbol") or p.get("name")):
                    items.append((str(p.get("symbol") or p.get("name")), p))
            items.sort()
        else:
            items = []
        for name, p in items:
            name = str(name)
            if isinstance(p, dict):
                qty = _num(p.get("qty", p.get("quantity", p.get("amount"))))
                avg = _num(p.get("avg_price", p.get("avg_entry_price",
                           p.get("entry_price", p.get("cost_basis")))))
                # avg price may be scaled like bars
                ps = self.price_scale.get(name, 1.0)
                last = self.closes.get(name, [0.0])[-1] if self.closes.get(name) else 0.0
                if avg > 0 and last > 0 and ps > 1 and avg > last * 50:
                    avg = avg / ps
            else:
                qty, avg = _num(p), 0.0
            if qty > 0:
                out[name] = (qty, avg)
        return out

    # ---------------------------------------------------------- strategy
    def on_batch(self, msg):
        seq = msg.get("seq")
        seq = int(seq) if isinstance(seq, (int, float)) and seq == seq else self.batch_count
        bars = msg.get("bars") or []
        if isinstance(bars, dict):
            bars = [dict(v, symbol=k) if isinstance(v, dict) else {}
                    for k, v in sorted(bars.items())]
        if isinstance(bars, list):
            for bar in bars:
                self._ingest_bar(bar)
        fills = msg.get("fills") or []
        if isinstance(fills, list):
            self.fills_seen += len(fills)
        account = msg.get("account") or {}
        if not isinstance(account, dict):
            account = {}
        cash = _num(account.get("cash"))
        equity = _num(account.get("equity"))
        positions = self._positions(account)
        self.batch_count += 1
        orders = self._decide(seq, cash, equity, positions)
        return {"type": "reply", "seq": seq, "orders": orders}

    def _features(self, name):
        xs = self.closes.get(name, [])
        if len(xs) < 8:
            return None
        last = xs[-1]
        ema6 = _ema(xs[-36:], 6)
        ema18 = _ema(xs[-72:], 18)
        hi48 = max(xs[-48:])
        hi24 = max(xs[-24:])
        ret = lambda n: (last / xs[-1 - n] - 1.0) if len(xs) > n and xs[-1 - n] > 0 else 0.0
        rets12 = [abs(xs[i] / xs[i - 1] - 1.0) for i in range(max(1, len(xs) - 12), len(xs))
                  if xs[i - 1] > 0]
        atr = sum(rets12) / len(rets12) if rets12 else 0.01
        seg = xs[-13:]
        path = sum(abs(seg[i] - seg[i - 1]) for i in range(1, len(seg)))
        er = abs(seg[-1] - seg[0]) / path if path > 0 else 0.0
        return {
            "last": last, "ema6": ema6, "ema18": ema18, "hi48": hi48,
            "hi24": hi24, "ret2": ret(2), "ret6": ret(6), "ret24": ret(24),
            "atr": atr, "er": er, "rsi": _rsi(xs),
            "disloc": last / hi48 - 1.0 if hi48 > 0 else 0.0,
            "prev_low": self.lows[name][-2] if len(self.lows.get(name, [])) >= 2 else last,
            "prev_close": xs[-2],
        }

    def _decide(self, seq, cash, equity, positions):
        if equity <= 0 or not self.symbols:
            return []
        min_notional = (self.capital / 10000.0) if self.capital > 0 else max(1.0, equity / 10000.0)
        feats = {}
        for name in self.symbols:
            f = self._features(name)
            if f:
                feats[name] = f
        if not feats:
            return []

        # position bookkeeping (entry bar, peak while held)
        held = set(positions)
        for name in sorted(held):
            if name not in self.held_prev:
                self.entry_bar[name] = seq
                self.peak_since_entry[name] = feats.get(name, {}).get("last", 0.0)
            elif name in feats:
                self.peak_since_entry[name] = max(
                    self.peak_since_entry.get(name, 0.0), feats[name]["last"])
        for name in sorted(self.held_prev - held):
            self.entry_bar.pop(name, None)
            self.peak_since_entry.pop(name, None)
            self.probes.pop(name, None)
        self.held_prev = held

        # ---- regime gate
        names = sorted(feats)
        breadth = sum(1 for n in names if feats[n]["last"] > feats[n]["ema18"]) / len(names)
        med24 = _median([feats[n]["ret24"] for n in names])
        med6 = _median([feats[n]["ret6"] for n in names])
        if breadth >= 0.70 and med24 > 0.02:
            gate = 0.97
        elif breadth >= 0.55 and med24 > 0.0:
            gate = 0.80
        elif breadth >= 0.45:
            gate = 0.55
        elif breadth >= 0.30:
            gate = 0.32
        else:
            gate = 0.15
        if med24 < -0.08 or med6 < -0.06:
            gate = min(gate, 0.12)
        elif med24 < -0.04:
            gate = min(gate, 0.30)
        # hysteresis: exposure climbs slowly, cuts fast
        if gate > self.exposure:
            self.exposure = min(gate, self.exposure + 0.35)
        else:
            self.exposure = gate

        # ---- equity brake
        self.peak_equity = max(self.peak_equity, equity)
        dd = 1.0 - equity / self.peak_equity if self.peak_equity > 0 else 0.0
        if dd > 0.16:
            self.brake = 0.25
        elif dd > 0.10:
            self.brake = min(self.brake, 0.5)
        elif dd < 0.04:
            self.brake = 1.0
        exposure = self.exposure * self.brake

        # end-of-window taper: no fresh risk into the flatten
        late = seq >= TOTAL_BARS - 6
        if seq >= TOTAL_BARS - 3:
            exposure = min(exposure, 0.35)
        elif late:
            exposure = min(exposure, 0.70)

        # ---- sleeve credits
        credits = {}
        for name in names:
            f = feats[name]
            credit = 0.0
            # Lantern ladder: deep dislocation + exhaustion + reclaim
            d = f["disloc"]
            if d <= -0.10:
                exhausted = (f["last"] > f["prev_low"] and f["ret2"] > -0.012
                             and f["last"] >= f["prev_close"] * 0.998)
                reclaim = f["last"] > f["ema6"] or f["rsi"] < 42.0
                if exhausted and reclaim:
                    depth = min(1.0, (-d - 0.06) / 0.20)
                    snap = min(1.0, max(0.0, f["ret2"] + 0.01) / 0.05)
                    credit += 0.55 + 1.15 * depth + 0.45 * snap
                    if f["rsi"] < 35.0:
                        credit += 0.25
            # Compass rider: relative strength, efficient tape, near high
            rs = f["ret24"] - med24
            if (rs > 0.01 and f["er"] > 0.25 and f["ema6"] > f["ema18"]
                    and f["last"] >= 0.965 * f["hi24"] and f["ret6"] > -0.01):
                credit += 0.65 + min(1.1, rs * 6.0) + 0.5 * f["er"]
            # Keel ballast
            if name in KEEL and breadth >= 0.50 and f["last"] > f["ema18"]:
                credit += 0.62 if breadth >= 0.70 else 0.38
            if credit > 0:
                if name in held:
                    credit *= 1.15  # incumbency bonus
                credits[name] = credit

        ranked = sorted(credits.items(), key=lambda kv: (-kv[1], kv[0]))
        # concentrate when the gate is strong (four names near the cap beat
        # six diluted ones in a broad uptrend); diversify when it is not
        max_names = 4 if exposure >= 0.75 else MAX_NAMES
        chosen = ranked[:max_names]
        total_credit = sum(c for _, c in chosen)
        targets = {}
        if total_credit > 0 and exposure > 0:
            for name, c in chosen:
                targets[name] = min(CAP_W, exposure * c / total_credit)
            # redistribute cap overflow once, deterministically
            spill = exposure - sum(targets.values())
            if spill > 0.005:
                room = [(n, CAP_W - targets[n]) for n, _ in chosen
                        if targets[n] < CAP_W - 1e-9]
                room_total = sum(r for _, r in room)
                if room_total > 0:
                    for n, r in room:
                        targets[n] += min(r, spill * r / room_total)

        # ---- hard exits override targets
        forced_sell = set()
        for name in sorted(held):
            f = feats.get(name)
            qty, avg = positions[name]
            if not f or avg <= 0:
                continue
            last = f["last"]
            pnl = last / avg - 1.0
            stop = max(0.04, min(0.09, 3.5 * f["atr"]))
            age = seq - self.entry_bar.get(name, seq)
            peak = self.peak_since_entry.get(name, last)
            if pnl <= -stop:
                forced_sell.add(name)
            elif peak > avg * 1.06 and last < peak * 0.91:
                forced_sell.add(name)          # trailing profit lock
            elif age >= 28 and pnl < 0.01 and name not in credits:
                forced_sell.add(name)          # stale / no snapback
            elif name in self.probes and seq >= self.probes[name]:
                forced_sell.add(name)          # pacer probe round-trip
        for name in forced_sell:
            targets.pop(name, None)

        # ---- translate targets to orders
        orders = []
        cash_left = cash * 0.995
        sells, buys = [], []
        for name in sorted(set(list(targets) + list(held))):
            f = feats.get(name)
            if not f:
                continue
            qty, avg = positions.get(name, (0.0, 0.0))
            qs = self.qty_scale.get(name, 1.0)
            cur_val = (qty / qs) * f["last"] * self._quote_per_price_unit(name, equity, positions, feats)
            cur_w = cur_val / equity if equity > 0 else 0.0
            tgt_w = targets.get(name, 0.0)
            if name in forced_sell:
                if qty > 0:
                    sells.append((name, qty))
                continue
            if tgt_w == 0.0 and qty > 0:
                # exit hysteresis: a held name that merely fell out of the
                # credit ranking but whose tape is still healthy is kept;
                # selling and re-buying it would only pay the spread twice
                healthy = f["last"] > f["ema18"] and f["ret6"] > -0.02
                if healthy and breadth >= 0.40:
                    continue
                sells.append((name, qty))
                continue
            delta = tgt_w - cur_w
            spacing_ok = seq - self.last_trade_bar.get(name, -99) >= 8
            if delta > 0:
                # ladder: target climbs in tranches, adds need reclaim
                step = 0.12 if name in held else (0.245 if exposure >= 0.75 else 0.20)
                add_w = min(delta, step)
                if name in held and avg > 0 and f["last"] < avg * 1.005 \
                        and f["disloc"] > -0.16:
                    add_w = 0.0  # no averaging into a falling lantern
                if late and name not in held:
                    add_w = 0.0
                # anti-churn band: only trade moves that clear costs by far
                if add_w < 0.05 or (delta < 0.35 * max(tgt_w, 0.01) and cur_w > 0):
                    add_w = 0.0
                if add_w > 0 and spacing_ok:
                    buys.append((name, add_w * equity))
            elif delta < 0 and qty > 0:
                if -delta > 0.07 and -delta > 0.40 * cur_w:
                    frac = min(1.0, -delta / cur_w) if cur_w > 0 else 1.0
                    sells.append((name, qty * frac))

        # ---- min-trades pacer (guardrail: >= 8 trades)
        projected = self.fills_seen + len(sells) + len(buys)
        if seq >= 44 and projected < 10 and seq <= TOTAL_BARS - 8 \
                and not self.probes:
            cands = [n for n in names if n not in held and n not in targets]
            if cands:
                pick = max(cands, key=lambda n: (feats[n]["ret6"], n))
                notional = max(min_notional * 3, 0.004 * equity)
                if cash_left > notional:
                    buys.append((pick, notional))
                    self.probes[pick] = seq + 2

        idx = 0
        for name, qty in sells[:MAX_ORDERS]:
            orders.append({
                "side": "sell", "client_id": "%d-%d-%s-sell" % (seq, idx, name),
                "symbol": name, "qty": int(qty) if float(qty).is_integer() else qty,
                "max_slippage_bps": 300,
            })
            self.last_trade_bar[name] = seq
            idx += 1
        for name, notional in buys:
            if len(orders) >= MAX_ORDERS:
                break
            notional = min(notional, cash_left)
            if notional < min_notional:
                continue
            orders.append({
                "side": "buy", "client_id": "%d-%d-%s-buy" % (seq, idx, name),
                "symbol": name, "notional_quote_units": int(notional),
                "max_slippage_bps": 300,
            })
            cash_left -= notional
            self.last_trade_bar[name] = seq
            idx += 1
        return orders

    def _quote_per_price_unit(self, name, equity, positions, feats):
        """Quote units per 1.0 of real price, inferred scale-invariantly.

        Position value in quote units = qty/qty_scale * price * k. We do not
        know k (micro-USDC vs dollars) a priori; but weights only need the
        ratio value/equity, and equity is in quote units. Estimate k from
        capital: capital quote units == $10,000, and prices are real dollars,
        so k = capital / 10000. Falls back to 1 when capital is unknown
        (then equity is presumably already in dollars)."""
        if self.capital > 0:
            return self.capital / 10000.0
        return 1.0


def main():
    bot = Bot()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        kind = msg.get("type")
        if kind == "hello":
            bot.on_hello(msg)
        elif kind == "batch":
            reply = bot.on_batch(msg)
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
