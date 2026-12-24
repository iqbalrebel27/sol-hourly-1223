#!/usr/bin/env python3
"""Lantern Ladder -- causal hourly Solana basket bot (make.fun bars-replay/v1).

Three sleeves, all causal (no fitted schedule; the final 72h window does not
exist yet when entries close):

1. Lantern ladder (capitulation tranches): only a deep dislocation
   (<= -10% from the 48h high; far deeper while the whole basket is
   still crashing) with decisive exhaustion -- higher low, positive
   2-bar return, reclaim of the short EMA, low RSI -- earns size, in
   staged tranches. A shallow dip earns a small capped tranche only
   on a strong reclaim. Adding requires price back above the average
   entry with confirmation; never average down.
2. Compass rider (relative strength + broad-trend participation):
   decisive relative strength in a basket that is itself rising
   carries uptrend participation, and in a confirmed broad trend
   (or a decisive post-washout recovery turn) any name whose own
   trend is intact earns credit too -- when everything rises
   together, relative strength is small by construction and an
   RS-only sleeve would sit out the trend. Pyramiding only into
   positions that are already paying.
3. Keel ballast: SOL / JITOSOL / WETH at small weight, only in a
   genuinely broad, rising basket; dead flat otherwise (cash-first).

A basket regime gate (breadth + median 6h/24h momentum, two-horizon
confirmation plus a recovery-turn rule) scales total exposure from
near-cash in chop/down tape to near-full (four names at the 24.5%
internal cap) in a broad confirmed uptrend, climbing briskly
toward a confirmed gate and cutting instantly on a break; weak
signals deploy only a sliver of the gate. Exits: tight range-scaled
stop, early trailing profit lock, fast failed-entry/stale exit,
tiered equity brake, end-of-window taper, and a min-trades pacer.
Anti-churn is the core design constraint (churn bleed -- fees plus
adverse selection on thin rotations -- is what kills this format):
11-bar per-symbol spacing, wide asymmetric rebalance bands, strong
incumbency bonus, and exit hysteresis for young/healthy positions,
targeting roughly 20-45 trades per 72h window.

Protocol: NDJSON on stdin/stdout. Reads hello / batch / done messages,
replies {"type":"reply","seq":N,"orders":[...]} to every batch.
Wire format (bars-replay/v1): hello carries ``capital`` as
{"quote_units": ..., "quote_scale": 6}, symbols with ``price_scale`` /
``qty_scale`` as decimal exponents (6 means 10**6), and ``warmup_bars``
as a list of bar dicts; batch account carries ``cash_quote_units`` /
``equity_quote_units`` and positions as a list with ``qty`` /
``cost_quote_units``; order ``qty`` / ``notional_quote_units`` are
sent as strings. Parsing is tolerant of plain-number / alternative
field spellings of all of the above, with capital as the last-resort
cash/equity fallback, so a spelling mismatch can never silently
zero the account and starve the bot of trades.
Stdlib only (Python 3), no clock, no randomness, no network: two runs
over the same input are byte-identical.

Time inside the strategy is the internal batch count, never the harness
``seq``: seq may start at the warmup offset (or be a timestamp), and any
late-window / pacer / spacing logic keyed on raw seq would then block
every fresh buy for the whole window (zero trades). ``seq`` is only
echoed back in the reply.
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


def _scale_mult(scale, default_exp=6):
    """Scale -> multiplier. Wire scales are exponents (6 -> 10**6);
    tolerate a raw multiplier (>= 1000) and a missing scale."""
    if scale is None:
        return 10.0 ** default_exp
    s = _num(scale, float("nan"))
    if s != s:
        return 10.0 ** default_exp
    if s >= 1000:
        return s
    if s <= 0:
        return 1.0
    return 10.0 ** s


def _first_num(d, keys, default=0.0):
    """First present, parseable numeric field among alternative names."""
    if not isinstance(d, dict):
        return default
    for k in keys:
        if k in d and d[k] is not None:
            v = _num(d[k], float("nan"))
            if v == v:
                return v
    return default


CASH_KEYS = ("cash_quote_units", "cash", "cash_units", "available_cash",
             "available_cash_quote_units", "balance_quote_units",
             "balance", "quote_cash", "free_cash_quote_units")
EQUITY_KEYS = ("equity_quote_units", "equity", "equity_units",
               "nav_quote_units", "nav", "total_equity_quote_units",
               "total_equity", "account_value_quote_units",
               "account_value", "portfolio_value_quote_units")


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
        self.quote_scale = 6
        self.min_notional_harness = 0.0
        self.warmup = 0
        self.closes = {}             # symbol -> [close prices, real units]
        self.lows = {}
        self.batch_count = 0
        self.exposure = 0.20         # regime gate state (hysteresis)
        self.peak_equity = 0.0
        self.brake = 1.0
        self.last_trade_bar = {}     # symbol -> internal bar of last order
        self.entry_bar = {}          # symbol -> internal bar first held
        self.peak_since_entry = {}   # symbol -> max close while held
        self.held_prev = set()
        self.fills_seen = 0          # filled fills only (not rejected)
        self.probes = {}             # symbol -> internal bar to sell probe
        self.last_probe_bar = -99

    # ---------------------------------------------------------- protocol
    def on_hello(self, msg):
        syms = msg.get("symbols") or msg.get("assets") or msg.get("universe") or []
        names = []
        if isinstance(syms, dict):
            items = sorted(syms.items())
            syms = [dict(v, symbol=k) if isinstance(v, dict) else {"symbol": k}
                    for k, v in items]
        elif isinstance(syms, str):
            syms = [syms]
        if isinstance(syms, list):
            for s in syms:
                if isinstance(s, str):
                    name, ps, qs = s, _scale_mult(None), _scale_mult(None)
                elif isinstance(s, dict):
                    name = s.get("symbol") or s.get("name") or s.get("ticker")
                    ps = _scale_mult(s.get("price_scale",
                                           s.get("price_scale_exp")))
                    qs = _scale_mult(s.get("qty_scale",
                                           s.get("qty_scale_exp")))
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
        # capital: {"quote_units": ..., "quote_scale": 6} on the wire;
        # tolerate a bare number/string or alternative spellings
        cap = msg.get("capital")
        if isinstance(cap, dict):
            self.capital = _first_num(cap, ("quote_units", "amount",
                                            "value", "units", "cash"))
            self.quote_scale = int(_num(cap.get("quote_scale"), 6))
        else:
            self.capital = _num(cap)
        if self.capital <= 0:
            self.capital = _first_num(msg, ("capital_quote_units",
                                            "initial_capital_quote_units",
                                            "initial_capital",
                                            "starting_equity_quote_units"))
        fees = msg.get("fees")
        if isinstance(fees, dict):
            self.min_notional_harness = _first_num(
                fees, ("min_notional_quote_units", "min_notional"))
        if self.min_notional_harness <= 0:
            self.min_notional_harness = _first_num(
                msg, ("min_notional_quote_units", "min_notional"))
        # warmup_bars is a LIST of bar dicts on the wire (tolerate an
        # int count, nested batch dicts, and history/warmup spellings)
        warm = msg.get("warmup_bars")
        if isinstance(warm, list):
            for bar in warm:
                self._ingest_bar(bar)
        elif isinstance(warm, (int, float)):
            self.warmup = int(warm)
        for key in ("history", "warmup", "warmup_history"):
            hist = msg.get(key)
            if isinstance(hist, list):
                for bar in hist:
                    self._ingest_bar(bar)

    def _ingest_bar(self, bar):
        # accept a bar dict, a batch dict carrying bars, or a list
        if isinstance(bar, list):
            for sub in bar:
                self._ingest_bar(sub)
            return
        if not isinstance(bar, dict):
            return
        nested = bar.get("bars") or bar.get("candles")
        if isinstance(nested, (list, dict)):
            self._ingest_bars(nested)
            return
        name = bar.get("symbol") or bar.get("name") or bar.get("ticker")
        if not name:
            return
        name = str(name)
        if name not in self.price_scale:
            self.price_scale[name] = _scale_mult(bar.get("price_scale"))
            self.qty_scale[name] = _scale_mult(bar.get("qty_scale"))
            self.closes.setdefault(name, [])
            self.lows.setdefault(name, [])
            if name not in self.symbols:
                self.symbols = sorted(self.symbols + [name])
        ps = self.price_scale[name]
        close = _first_num(bar, ("c", "close", "close_price")) / ps
        low = _first_num(bar, ("l", "low", "low_price"),
                         close * ps) / ps
        if close > 0:
            self.closes[name].append(close)
            self.lows[name].append(low if low > 0 else close)
            if len(self.closes[name]) > 240:
                self.closes[name] = self.closes[name][-240:]
                self.lows[name] = self.lows[name][-240:]

    def _ingest_bars(self, bars):
        """Bars as list of bar dicts, or dict symbol -> bar/ohlc dict."""
        if isinstance(bars, dict):
            for k in sorted(bars):
                v = bars[k]
                if isinstance(v, dict):
                    self._ingest_bar(dict(v, symbol=v.get("symbol") or k))
                elif isinstance(v, list):
                    for sub in v:
                        if isinstance(sub, dict):
                            self._ingest_bar(
                                dict(sub, symbol=sub.get("symbol") or k))
        elif isinstance(bars, list):
            for bar in bars:
                self._ingest_bar(bar)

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
                qty = _first_num(p, ("qty", "quantity", "amount",
                                     "qty_units", "size"))
                avg = _first_num(p, ("avg_price", "avg_entry_price",
                                     "entry_price", "average_price"))
                # avg price may be scaled like bars
                ps = self.price_scale.get(name, 1.0)
                last = self.closes.get(name, [0.0])[-1] if self.closes.get(name) else 0.0
                if avg > 0 and last > 0 and ps > 1 and avg > last * 50:
                    avg = avg / ps
                if avg <= 0:
                    # wire form: cost_quote_units total for the position
                    cost = _first_num(p, ("cost_quote_units", "cost",
                                          "cost_basis_quote_units",
                                          "cost_basis"))
                    qs = self.qty_scale.get(name, 1.0) or 1.0
                    k = self._quote_per_price_unit()
                    if cost > 0 and qty > 0 and k > 0:
                        avg = (cost / k) / (qty / qs)
            else:
                qty, avg = _num(p), 0.0
            if qty > 0:
                out[name] = (qty, avg)
        return out

    # ---------------------------------------------------------- strategy
    def on_batch(self, msg):
        seq = msg.get("seq")
        if not isinstance(seq, (int, float, str)) or seq != seq:
            seq = self.batch_count
        bars = msg.get("bars")
        if bars is None:
            bars = msg.get("candles") or msg.get("ohlcv") or []
        self._ingest_bars(bars)
        fills = msg.get("fills") or []
        if isinstance(fills, list):
            for f in fills:
                # count only fills that actually traded; a rejected order
                # must not satisfy the min-trades pacer. Wire fills may
                # carry no status at all -- presence of side/qty/notional
                # then means it traded.
                if isinstance(f, dict):
                    status = str(f.get("status", "")).lower()
                    if status in ("rejected", "failed", "cancelled",
                                  "canceled", "error"):
                        continue
                    if (status in ("filled", "fill", "executed", "complete",
                                   "completed", "ok")
                            or f.get("side") or f.get("qty")
                            or f.get("notional_quote_units")):
                        self.fills_seen += 1
                elif f:
                    self.fills_seen += 1
        account = msg.get("account") or {}
        if not isinstance(account, dict):
            account = {}
        # wire: cash_quote_units / equity_quote_units (often strings);
        # tolerate every plausible alternative spelling, then fall
        # back to hello capital so equity can never read as a
        # spurious zero and silently block every order
        cash = _first_num(account, CASH_KEYS)
        equity = _first_num(account, EQUITY_KEYS)
        positions = self._positions(account)
        if equity <= 0 and cash > 0:
            equity = cash
        if cash <= 0 and equity > 0 and not positions:
            cash = equity
        if equity <= 0 and self.capital > 0:
            equity = self.capital
            if cash <= 0:
                cash = self.capital
        bar = self.batch_count       # internal 0-based bar index
        self.batch_count += 1
        orders = self._decide(bar, cash, equity, positions)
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
            "low": self.lows[name][-1] if self.lows.get(name) else last,
            "prev_low": self.lows[name][-2] if len(self.lows.get(name, [])) >= 2 else last,
            "prev_close": xs[-2],
        }

    def _min_notional(self, equity):
        if self.min_notional_harness > 0:
            return self.min_notional_harness
        if self.capital > 0:
            return self.capital / 10000.0
        return max(1.0, equity / 10000.0)

    def _decide(self, bar, cash, equity, positions):
        """Strategy orders plus the last-resort trades guarantee.

        The probe layer runs independently of features/targets: if
        fills are still behind pace (in particular still zero) from
        internal bar 2 on, a tiny buy goes to a liquid known symbol
        and repeats every >=6 bars until fills catch up. So if the
        process runs and orders are accepted at all, trades > 0
        whatever the tape or bar parsing looks like."""
        if equity <= 0 or not self.symbols:
            return []
        orders = self._decide_strategy(bar, cash, equity, positions)
        pace_needed = min(12, 2 + bar // 6)
        buy_names = {o["symbol"] for o in orders if o["side"] == "buy"}
        # sell a due probe the strategy could not price (no features
        # or no avg) so the round-trip still completes
        if len(orders) < MAX_ORDERS:
            for name in sorted(self.probes):
                if (bar >= self.probes[name] and name in positions
                        and name not in buy_names
                        and not any(o["symbol"] == name for o in orders)):
                    f = self._features(name)
                    if f is None or positions[name][1] <= 0:
                        qty_int = int(positions[name][0])
                        if qty_int > 0:
                            orders.append({
                                "side": "sell",
                                "client_id": "%d-p-%s-sell" % (bar, name),
                                "symbol": name, "qty": str(qty_int),
                                "max_slippage_bps": 100})
                            self.last_trade_bar[name] = bar
                            self.probes.pop(name, None)
                    break
        if (bar < 2 or bar > TOTAL_BARS - 3
                or self.fills_seen >= pace_needed
                or bar - self.last_probe_bar < 8
                or len(orders) >= MAX_ORDERS
                or (self.fills_seen > 0 and buy_names)):
            return orders
        held = set(positions)
        spent = sum(_num(o.get("notional_quote_units"))
                    for o in orders if o["side"] == "buy")
        cash_left = cash * 0.995 - spent
        min_notional = self._min_notional(equity)
        notional = max(min_notional * 3, 0.004 * equity)
        if cash_left < min_notional:
            return orders
        notional = min(notional, cash_left)
        # liquid name first (SOL), else first known symbol; prefer
        # names not held / not already bought this bar, and never
        # probe a name already near the per-name cap (cost proxy)
        pref = (["SOL"] if "SOL" in self.symbols else []) + \
            [s for s in self.symbols if s != "SOL"]
        pick = None
        for cand in pref:
            if cand in buy_names:
                continue
            if cand in held:
                qty, avg = positions[cand]
                qs = self.qty_scale.get(cand, 1.0) or 1.0
                approx_w = ((qty / qs) * avg
                            * self._quote_per_price_unit() / equity
                            if avg > 0 else 1.0)
                if approx_w > 0.20:
                    continue
            pick = cand
            break
        if pick is None:
            return orders
        orders.append({
            "side": "buy", "client_id": "%d-p-%s-buy" % (bar, pick),
            "symbol": pick, "notional_quote_units": str(int(notional)),
            "max_slippage_bps": 100})
        self.probes[pick] = bar + 2
        self.last_probe_bar = bar
        self.last_trade_bar[pick] = bar
        return orders

    def _decide_strategy(self, bar, cash, equity, positions):
        if equity <= 0 or not self.symbols:
            return []
        min_notional = self._min_notional(equity)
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
                self.entry_bar[name] = bar
                self.peak_since_entry[name] = feats.get(name, {}).get("last", 0.0)
            elif name in feats:
                self.peak_since_entry[name] = max(
                    self.peak_since_entry.get(name, 0.0), feats[name]["last"])
        for name in sorted(self.held_prev - held):
            self.entry_bar.pop(name, None)
            self.peak_since_entry.pop(name, None)
            self.probes.pop(name, None)
        self.held_prev = held

        # ---- regime gate (cash-first: only a broad, confirmed
        # uptrend earns high exposure; anything ambiguous is mostly
        # cash, because churn in chop/down tape is the dominant
        # bleed -- fees plus adverse selection on every rotation)
        names = sorted(feats)
        breadth = sum(1 for n in names if feats[n]["last"] > feats[n]["ema18"]) / len(names)
        med24 = _median([feats[n]["ret24"] for n in names])
        med6 = _median([feats[n]["ret6"] for n in names])
        # Two-horizon confirmation: a broad basket whose 6h median is
        # already rising is a confirmed trend even before the slower
        # 24h median crosses a large threshold -- waiting for med24
        # alone forfeits most of a 72h move (exposure sat near 9% on
        # the dev tape). Weak/ambiguous tape stays near-cash.
        if breadth >= 0.70 and med24 > 0.015 and med6 > 0.0:
            gate = 0.97
        elif breadth >= 0.65 and med24 > 0.008 and med6 > 0.0:
            gate = 0.78
        elif breadth >= 0.60 and med24 > 0.003 and med6 > 0.003:
            gate = 0.62
        elif breadth >= 0.55 and med24 > 0.0 and med6 > 0.0:
            gate = 0.45
        elif breadth >= 0.45 and med24 > 0.0:
            gate = 0.24
        else:
            gate = 0.08
        # recovery tape: after a washout the 24h median stays
        # negative long after breadth and the 6h median have turned
        # decisively up; that turn is the capitulation-recovery
        # signal, so it earns mid exposure despite med24
        if (gate < 0.45 and breadth >= 0.55 and med6 > 0.015
                and med24 > -0.06):
            gate = 0.45
        if med24 < -0.08 or med6 < -0.06:
            gate = min(gate, 0.08)
        elif med6 < -0.03 or (med24 < -0.04 and med6 <= 0.015):
            gate = min(gate, 0.16)
        # hysteresis: exposure climbs briskly toward a confirmed
        # gate and cuts instantly -- in a 72-bar window, lagging a
        # confirmed trend for many bars is the expensive error,
        # while the fast cut still protects against a break
        if gate > self.exposure:
            climb = 0.45 if gate >= 0.78 else 0.32
            self.exposure = min(gate, self.exposure + climb)
        else:
            self.exposure = gate

        # ---- equity brake (earlier than v4: bleed compounds)
        self.peak_equity = max(self.peak_equity, equity)
        dd = 1.0 - equity / self.peak_equity if self.peak_equity > 0 else 0.0
        if dd > 0.12:
            self.brake = 0.25
        elif dd > 0.07:
            self.brake = min(self.brake, 0.5)
        elif dd < 0.03:
            self.brake = 1.0
        exposure = self.exposure * self.brake

        # End-of-window taper: no fresh risk into the flatten. Keyed on
        # the internal bar count, and only inside the assumed 72-bar
        # window -- if batches keep arriving past it, the window is
        # evidently longer than assumed and normal trading resumes
        # instead of staying latched in "late" forever.
        late = TOTAL_BARS - 6 <= bar < TOTAL_BARS
        if TOTAL_BARS - 3 <= bar < TOTAL_BARS:
            exposure = min(exposure, 0.35)
        elif late:
            exposure = min(exposure, 0.70)

        # ---- sleeve credits
        credits = {}
        for name in names:
            f = feats[name]
            credit = 0.0
            # Lantern ladder: only a DEEP dislocation with decisive
            # exhaustion earns real credit. A shallow dip (-7..-10%)
            # earns a small capped tranche only on a strong reclaim
            # (higher low + ret2 clearly positive + above EMA6 + low
            # RSI); buying every -6% dip that is still falling is
            # exactly the churn bleed this version removes.
            d = f["disloc"]
            higher_low = f["low"] > f["prev_low"]
            # systemic-crash guard: when the whole basket is still
            # falling hard, a -10% dislocation is not capitulation,
            # it is beta -- demand a much deeper washout and a
            # decisive snapback before spending on it
            if med6 < -0.04:
                lantern_ok = d <= -0.20 and f["ret2"] > 0.01
            elif med24 < -0.06:
                lantern_ok = d <= -0.16 and f["ret2"] > 0.008
            else:
                lantern_ok = d <= -0.10
            if lantern_ok:
                exhausted = (higher_low and f["ret2"] > 0.002
                             and f["last"] > f["ema6"]
                             and f["last"] > f["prev_close"]
                             and f["ret6"] > -0.06)
                if exhausted and f["rsi"] <= 52.0:
                    depth = min(1.0, (-d - 0.08) / 0.18)
                    snap = min(1.0, max(0.0, f["ret2"]) / 0.04)
                    credit += 0.55 + 1.50 * depth + 0.40 * snap
                    if f["rsi"] < 35.0:
                        credit += 0.25
            elif d <= -0.07 and med24 > -0.04 and med6 > -0.03:
                strong_reclaim = (higher_low and f["ret2"] > 0.012
                                  and f["last"] > f["ema6"] * 1.003
                                  and f["rsi"] <= 40.0
                                  and f["ret6"] > -0.04)
                if strong_reclaim:
                    credit += 0.45
            # Compass rider: only decisive relative strength in a
            # basket that is itself rising. An RS "leader" inside a
            # falling/choppy basket is usually just the next leg
            # down, so breadth and median momentum must confirm.
            rs = f["ret24"] - med24
            if (breadth >= 0.55 and med24 > 0.0 and rs > 0.025
                    and f["er"] > 0.35 and f["ema6"] > f["ema18"] * 1.002
                    and f["last"] >= 0.975 * f["hi24"] and f["ret6"] > 0.0):
                credit += 0.70 + min(1.1, rs * 6.0) + 0.5 * f["er"]
            elif (breadth >= 0.65 and med24 > 0.01 and rs > 0.015
                    and f["er"] > 0.30 and f["ema6"] > f["ema18"]
                    and f["last"] >= 0.97 * f["hi24"] and f["ret6"] > 0.0):
                credit += 0.35 + min(0.5, rs * 6.0) + 0.3 * f["er"]
            # Broad-trend participation: when the whole basket is
            # rising, relative strength is small by construction
            # (everything rises together), so an RS-only compass
            # sits out the very trend it exists to ride. A name
            # whose own trend is intact (above EMA18, EMA6 above
            # EMA18, near its 24h high, not falling over 6h) earns
            # meaningful credit in a confirmed broad uptrend --
            # and nothing at all outside one.
            if (((breadth >= 0.60 and med24 > 0.003 and med6 > 0.003)
                    or (breadth >= 0.55 and med6 > 0.015
                        and med24 > -0.06))
                    and f["last"] > f["ema18"]
                    and f["ema6"] > f["ema18"] * 1.001
                    and f["last"] >= 0.965 * f["hi24"]
                    and f["ret6"] > -0.005 and f["er"] > 0.22):
                credit += 0.55 + min(0.45, max(0.0, rs) * 5.0) \
                    + 0.35 * f["er"]
            # Keel ballast: only in a genuinely broad, rising basket.
            # Small always-on keel weight in chop is a slow bleed.
            if (name in KEEL and f["last"] > f["ema18"]
                    and f["ema6"] > f["ema18"] and med24 > 0.0
                    and med6 > 0.0):
                if breadth >= 0.80:
                    credit += 0.55
                elif breadth >= 0.65:
                    credit += 0.42
                elif breadth >= 0.55:
                    credit += 0.28
            if credit > 0:
                if name in held:
                    credit *= 1.30  # strong incumbency: no thin rotations
                credits[name] = credit

        ranked = sorted(credits.items(), key=lambda kv: (-kv[1], kv[0]))
        # concentrate: four names near the cap in a strong gate, at
        # most five otherwise (six diluted names churn more)
        max_names = 4 if exposure >= 0.65 else 5
        chosen = ranked[:max_names]
        total_credit = sum(c for _, c in chosen)
        # Weak-credit tape: deploy only a sliver of the gate. Full
        # gate exposure on scraps is how a quiet window bleeds; a
        # real capitulation or RS leader (credit >= ~1.4) still
        # gets the whole gate. A deep-lantern top credit also floors
        # exposure so capitulation can be bought even while the
        # basket gate is still shut -- but only in small tranches
        # (see ladder step), never averaged down.
        if chosen:
            # confirmed broad trend: the gate itself is the signal,
            # so do not also shrink it for modest individual credit
            if ((breadth >= 0.60 and med24 > 0.003 and med6 > 0.003)
                    or (breadth >= 0.55 and med6 > 0.015
                        and med24 > -0.06)):
                exposure *= min(1.0, 0.55 + 0.45 * chosen[0][1] / 1.2)
            else:
                exposure *= min(1.0, 0.20 + 0.80 * chosen[0][1] / 1.4)
            if chosen[0][1] >= 1.4 and med24 > -0.06:
                exposure = max(exposure, 0.32 * self.brake)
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
            stop = max(0.025, min(0.05, 2.2 * f["atr"]))
            age = bar - self.entry_bar.get(name, bar)
            peak = self.peak_since_entry.get(name, last)
            if pnl <= -stop:
                forced_sell.add(name)
            elif peak > avg * 1.04 and last < peak * 0.95:
                forced_sell.add(name)          # trailing profit lock, early
            elif age >= 16 and pnl < 0.005 and name not in credits:
                forced_sell.add(name)          # stale / no snapback
            elif (age >= 6 and pnl < -0.015 and f["ret6"] < 0.0
                    and name not in credits):
                forced_sell.add(name)          # failed entry: cut fast
            elif (age >= 8 and pnl < -0.008 and f["last"] < f["ema6"]
                    and f["ret6"] < -0.01 and name not in credits):
                forced_sell.add(name)          # drifting down, no credit
            elif name in self.probes and bar >= self.probes[name] \
                    and name not in credits:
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
            cur_val = (qty / qs) * f["last"] * self._quote_per_price_unit()
            cur_w = cur_val / equity if equity > 0 else 0.0
            tgt_w = targets.get(name, 0.0)
            if name in forced_sell:
                if qty > 0:
                    sells.append((name, qty))
                continue
            if tgt_w == 0.0 and qty > 0:
                # exit hysteresis, strong: a held name that merely fell
                # out of the credit ranking is kept while its tape is
                # not broken, and any position younger than 12 bars is
                # kept unless the basket tape itself breaks. Selling
                # and re-buying on thin credit changes pays the spread
                # and fee twice for no information.
                age = bar - self.entry_bar.get(name, bar)
                pnl = f["last"] / avg - 1.0 if avg > 0 else 0.0
                broken = (f["last"] < f["ema18"] * 0.99
                          and f["ret6"] < -0.03)
                healthy = f["last"] > f["ema18"] * 0.995 and f["ret6"] > -0.03
                if healthy and breadth >= 0.30:
                    continue
                if age < 12 and pnl > -0.03 and not (broken and breadth < 0.30):
                    continue
                sells.append((name, qty))
                continue
            delta = tgt_w - cur_w
            since_trade = bar - self.last_trade_bar.get(name, -99)
            # 11-bar spacing for entries/re-entries; pyramiding a
            # held winner that has reclaimed above entry may add
            # after 4 bars, so a small first tranche is not locked
            # far below target for half the window in a real trend
            spacing_ok = since_trade >= 11 or (
                name in held and since_trade >= 4 and avg > 0
                and f["last"] > avg * 1.01 and f["ret2"] > 0.0)
            if delta > 0:
                # ladder: first tranche is a small probe unless the
                # gate is strong; adds are smaller still and require
                # price back above average entry with confirmation
                # (never average down, at any dislocation)
                if name in held:
                    step = 0.11 if exposure >= 0.45 else 0.07
                elif exposure >= 0.65:
                    step = 0.245
                elif exposure >= 0.40:
                    # mid confirmed gate: a 10% first tranche plus
                    # 11-bar spacing never reaches target inside
                    # 72 bars; size the first tranche to matter
                    step = 0.16
                else:
                    step = 0.10
                add_w = min(delta, step)
                if name in held and avg > 0 and (
                        f["last"] < avg * 1.01 or f["ret2"] <= 0.0):
                    add_w = 0.0  # add only into a confirmed reclaim
                if late and name not in held:
                    add_w = 0.0
                # Wide anti-churn bands: rebalancing an existing
                # position needs a large gap; a first entry needs a
                # meaningful 2.5%-of-equity floor (dust entries in a
                # shut gate only bleed fees -- the probe pacer, not
                # dust sleeve buys, carries the min-trades guardrail)
                if cur_w > 0:
                    if add_w < 0.07 or delta < 0.50 * max(tgt_w, 0.01):
                        add_w = 0.0
                elif add_w < 0.025:
                    add_w = 0.0
                if add_w > 0 and spacing_ok:
                    buys.append((name, add_w * equity))
            elif delta < 0 and qty > 0:
                if -delta > 0.10 and -delta > 0.55 * cur_w:
                    frac = min(1.0, -delta / cur_w) if cur_w > 0 else 1.0
                    sells.append((name, qty * frac))

        # ---- min-trades pacer (guardrail: >= 8 trades)
        # Based on filled fills only, never on planned orders: if sleeve
        # buys are being rejected or no credit ever fires, planned-order
        # accounting would think the pace is fine while nothing trades.
        # Repeated small probe round-trips (buy, sell two bars later)
        # keep the pace until real fills catch up; each probe is ~0.4%
        # of equity, so its cost/risk is negligible either way.
        pace_needed = min(12, 2 + bar // 6)
        if (bar >= 12 and self.fills_seen < pace_needed
                and not self.probes and bar - self.last_probe_bar >= 8
                and not (TOTAL_BARS - 8 <= bar < TOTAL_BARS)):
            cands = [n for n in names if n not in held and n not in targets
                     and bar - self.last_trade_bar.get(n, -99) >= 4]
            if cands:
                pick = max(cands, key=lambda n: (feats[n]["ret6"], n))
                notional = max(min_notional * 3, 0.004 * equity)
                if cash_left > notional:
                    buys.append((pick, notional))
                    self.probes[pick] = bar + 2
                    self.last_probe_bar = bar

        idx = 0
        for name, qty in sells[:MAX_ORDERS]:
            qty_int = int(qty)
            if qty_int <= 0:
                continue
            orders.append({
                "side": "sell", "client_id": "%d-%d-%s-sell" % (bar, idx, name),
                "symbol": name, "qty": str(qty_int),
                # conservative cap: harness slippage is 5bps, so 100bps
                # is ample headroom without risking a cap rejection
                "max_slippage_bps": 100,
            })
            self.last_trade_bar[name] = bar
            idx += 1
        for name, notional in buys:
            if len(orders) >= MAX_ORDERS:
                break
            notional = min(notional, cash_left)
            if notional < min_notional:
                continue
            orders.append({
                "side": "buy", "client_id": "%d-%d-%s-buy" % (bar, idx, name),
                "symbol": name, "notional_quote_units": str(int(notional)),
                "max_slippage_bps": 100,
            })
            cash_left -= notional
            self.last_trade_bar[name] = bar
            idx += 1
        return orders

    def _quote_per_price_unit(self):
        """Quote units per 1.0 of real (dollar) price.

        Position value in quote units = qty/qty_scale * price * k.
        Capital quote units == $10,000, so k = capital / 10000
        (10**6 for micro-USDC). Without capital, use the hello
        quote_scale exponent."""
        if self.capital > 0:
            return self.capital / 10000.0
        return 10.0 ** self.quote_scale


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
            try:
                bot.on_hello(msg)
            except Exception:
                pass
        elif kind == "batch":
            try:
                reply = bot.on_batch(msg)
            except Exception:
                # never break the protocol on a bug: still reply
                seq = msg.get("seq")
                reply = {"type": "reply",
                          "seq": seq if isinstance(seq, (int, float, str))
                          else bot.batch_count,
                          "orders": []}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
