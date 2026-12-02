"""cbBTC trend dip-ladder bot for agent-fun/bars-replay/v1.

The frozen 24h dev window (1,440 one-minute bars) is a steady grind up,
not a range: BTC +2.87% ($58,777.82 -> $60,463.23), +1.32 / +1.56 /
+1.33% across the first three 360-bar blocks, then a -1.19% pullback in
the last block. Buy-and-hold makes +$28.70 with a 1.94% max drawdown.
A full-size round trip costs ~26 bps (4 bps fee + 2 bps slippage +
pool impact), so the money is in riding the trend leg, not in scalping
noise. The bot runs two sleeves on the single long-only CBBTC position:

  * TREND (the money): while the 60-bar SMA is rising (slope over the
    last 20 bars > 0), the close 25 bps or more below its 20-bar SMA
    buys a 333 USDC rung; each further 15 bps below adds another rung,
    up to 3 (999 USDC). It holds the leg until the trailing stop fires
    -- the close 80 bps below the highest close since entry -- then
    sells everything, or on a 120 bps stop, or after 1,200 bars held.
    (An earlier version exited on close-under-SMA60 / slope flip; that
    exit is twitchy in a grind, where a normal pullback puts the close
    under the slow mean the bar after entry, and it lost $3.38 on dev.
    The trailing stop rides the leg instead: +$19.83 trend-only.)
  * SCALP (the trade count, uptrends only): the close 15 bps or more
    below its 10-bar SMA buys a 100 USDC rung (the minimum buy); each
    further 6 bps below adds a rung, up to 4. It sells a third of the
    position at each recovery rung -- close 20 / 30 / 40 bps above
    the 10-bar SMA -- or the whole position on +40 bps profit, a
    100 bps stop, or 120 bars held. Scalp buys are gated on the slow
    trend: the 60-bar SMA must be rising AND the close above it, so
    the sleeve cannot catch a falling knife -- ungated it lost $7.38
    on the window's falling half, gated $2.65. A trend dip while a
    scalp position is open upgrades the whole position to the trend
    sleeve, so the slow exits take over.

Guards: a staged tranche worth under 100 USDC is never sent (the
engine rejects partial sells under the minimum), so such a tranche
becomes a sell of the whole position instead. Exit stages advance
only when a sell actually fills, never on decision, so a rejected
sell retries the same stage on the next bar. No new buys at/after
bar 1380 (avoid an end-of-window flatten loss), and a 30-bar pause
after a full sell before buying again. One order per reply at most;
every order names max_slippage_bps 100.

All arithmetic is integer (bps against an SMA, fill prices from the
batch), no wall clock, no network, no randomness: two runs on the
same bars emit identical orders.

Dev grade (exact integer fill model, replay.py, current kit bars):
  net PnL +$27.10, 13 trades, fees $1.58, max drawdown 1.49%,
  0 rejections; position flat at the end. Split-half robustness:
  first 720 bars +$23.30, last 720 bars -$2.65 (the last half is a
  rise-then-fall, +0.11% net). The parameter plateau is broad --
  trailing stop 80-90 bps, trend dip 25-30 bps, scalp dip 12-15 bps
  all end the window up $25-29 -- so the chosen point is mid-plateau,
  not a peak. Caveat: a 70 bps trailing stop collapses to -$3.59
  (whipsawed by normal pullbacks), so 80 bps sits 10 bps off a cliff
  edge; and dev PnL does NOT predict live results (the 30 Nov bot's
  dev +$11.46 became live -$4.46). A trend leg that never forms
  (flat/down live window) leaves the bot mostly flat, roughly
  break-even net of costs.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

SYMBOL = "CBBTC"

# --- trend sleeve: pullback vs the 20-bar mean while the 60-bar mean rises ---
TREND_FAST_WIN = 20         # bars in the dip mean
TREND_SLOW_WIN = 60         # bars in the trend mean
TREND_SLOPE_LOOKBACK = 20   # bars over which the slow mean must be rising
TREND_DIP_BP = 25           # entry: close this far below the fast mean, in bps
TREND_RUNG = 333_000_000    # quote units per rung (333 USDC)
TREND_RUNGS = 3             # max rungs (999 USDC)
TREND_STEP_BP = 15          # extra dip per further rung, in bps
TREND_STOP_BP = 120         # stop-loss, in bps under the average entry
TREND_HOLD_MAX = 1200       # bars: longest a trend position is held
TRAIL_BP = 80               # trailing stop: sell this far below the peak close, in bps

# --- scalp sleeve: dip vs the 10-bar mean, 100 USDC rungs ---
SCALP_WIN = 10              # bars in the fast mean
SCALP_DIP_BP = 15           # entry: close this far below the mean, in bps
SCALP_RUNG = 100_000_000    # quote units per rung (100 USDC, the minimum buy)
SCALP_RUNGS = 4             # max rungs (400 USDC)
SCALP_STEP_BP = 6           # extra dip per further rung, in bps
SCALP_EXITS_BP = (20, 30, 40)  # staged recovery exits, bps above mean
SCALP_PROFIT_BP = 40        # whole-position exit on this profit, in bps
SCALP_HOLD_MAX = 120        # bars: longest a scalp position is held
SCALP_STOP_BP = 100         # stop-loss, in bps under the average entry

MIN_NOTIONAL = 100_000_000  # quote units (100 USDC): smallest buy / partial sell
NO_BUY_AFTER = 1380         # bar: no new buys at/after this
SELL_COOLDOWN = 30          # bars to wait after a full sell before buying again
MAX_SLIP_BP = 100           # max_slippage_bps on every order


class Bot:
    """Keeps the close history and the open position's cost basis.

    Position state is updated only from fills the engine reports:
    a buy adds its notional to the cost, a sell scales the cost down
    in proportion to the quantity sold, and an exit stage advances
    only when its sell actually fills. A rejected order changes
    nothing, so the same decision is simply retried next bar.
    """

    def __init__(self):
        self.closes = []        # latest closes, ints (price_scale 5)
        self.slow_hist = []     # slow-mean value per bar, aligned with closes
        self.cost = 0           # quote units spent on the open position
        self.opened_seq = 0     # batch seq whose fill opened the position
        self.trungs = 0         # trend rungs bought in this position
        self.srungs = 0         # scalp rungs bought in this position
        self.sstage = 0         # scalp exit stages already filled
        self.sleeve = None      # 'trend' or 'scalp': which sleeve owns the position
        self.pending = None     # (side, sleeve, stage) of the order sent last bar
        self.cool_until = -1    # do not buy before this batch seq
        self.peak = 0           # highest close since the position opened

    def _held_qty(self, state):
        pos = state.positions.get(SYMBOL)
        return 0 if pos is None else int(pos.qty)

    def _avg_price(self, state):
        """Volume-weighted average entry price, or None if unknown.

        value(qty, price) = qty * price * 10**6 // 10**13, so price =
        cost * 10**13 // (qty * 10**6). Cost is the sum of buy
        notionals, which slightly overstates the true entry (fees and
        impact ate some of it), so the resulting pnl is conservative.
        """
        qty = self._held_qty(state)
        if qty <= 0 or self.cost <= 0:
            return None
        return self.cost * (10 ** 13) // (qty * (10 ** 6))

    def _pnl_bp(self, state, close):
        entry = self._avg_price(state)
        if entry is None or entry <= 0:
            return None
        return close * 10000 // entry - 10000

    def _sma(self, win):
        """Current win-bar SMA of the closes, or None if too few bars."""
        if len(self.closes) < win:
            return None
        return sum(self.closes[-win:]) // win

    def _z(self, close, win):
        """Close vs the win-bar SMA in bps, integer math."""
        sma = self._sma(win)
        if sma is None or sma <= 0:
            return None
        return close * 10000 // sma - 10000

    def _trend_up(self):
        """True when the slow mean is rising over the slope lookback."""
        n = len(self.slow_hist)
        if n <= TREND_SLOPE_LOOKBACK:
            return False
        return self.slow_hist[-1] > self.slow_hist[-1 - TREND_SLOPE_LOOKBACK]

    def _sell(self, state, qty, stage):
        """A sell order, sized so a partial sell never breaks the
        100 USDC minimum: a tranche worth less becomes a sell-all,
        which the minimum exempts."""
        held = self._held_qty(state)
        if qty <= 0 or held <= 0:
            return None
        if qty < held and state.value(SYMBOL, qty) < MIN_NOTIONAL:
            qty = held
        return {"side": "sell", "symbol": SYMBOL, "qty": qty,
                "max_slippage_bps": MAX_SLIP_BP, "_stage": stage}

    def _buy(self, state, amount, sleeve):
        room = state.weight_room(SYMBOL)
        amount = min(amount, state.cash, room)
        if amount < MIN_NOTIONAL:
            return None
        return {"side": "buy", "symbol": SYMBOL,
                "notional_quote_units": amount,
                "max_slippage_bps": MAX_SLIP_BP, "_sleeve": sleeve}

    def on_batch(self, state, batch):
        # Fold this batch's fills in first: they tell us what actually
        # happened to the order decided on the previous bar. Only a
        # filled order moves any state; a rejection leaves the stage
        # and the rungs exactly where they were.
        for fill in batch.get("fills", []):
            if fill.get("symbol") != SYMBOL:
                continue
            qty_now = self._held_qty(state)
            if fill.get("status") != "filled":
                self.pending = None
                continue
            if fill.get("side") == "buy":
                self.cost += int(fill["notional_quote_units"])
                pkind = (self.pending or (None, "scalp", None))[1]
                was_flat = qty_now - int(fill["qty"]) == 0
                if was_flat:
                    self.opened_seq = state.seq
                if pkind == "trend":
                    # A trend buy upgrades the whole position to the
                    # trend sleeve, even when it started as scalp.
                    self.sleeve = "trend"
                    self.trungs += 1
                else:
                    self.srungs += 1
                    if self.sleeve is None:
                        self.sleeve = "scalp"
            else:
                sold = int(fill["qty"])
                if qty_now > 0 and self.cost > 0:
                    self.cost = self.cost * qty_now // (qty_now + sold)
                stage = (self.pending or (None, None, None))[2]
                if stage is not None and self.sleeve == "scalp":
                    self.sstage = stage + 1
                if qty_now == 0:
                    self.cost = 0
                    self.opened_seq = 0
                    self.trungs = 0
                    self.srungs = 0
                    self.sstage = 0
                    self.sleeve = None
                    self.cool_until = state.seq + SELL_COOLDOWN
            self.pending = None

        # Record the bar that just closed; without it there is no
        # signal. Guard against a corrupt bar: a close that is
        # missing, zero, or negative must never enter the history. A
        # zero close would drag the means toward zero and fake a deep
        # dip, so such bars are skipped entirely and the bot waits for
        # the next clean bar instead of trading on poisoned data.
        for bar in batch.get("bars", []):
            if bar.get("symbol") != SYMBOL:
                continue
            close = bar.get("c")
            if close is None:
                continue
            close = int(close)
            if close <= 0:
                continue
            self.closes.append(close)
            slow = self._sma(TREND_SLOW_WIN)
            self.slow_hist.append(slow if slow is not None else 0)

        if state.positions.get(SYMBOL) is not None:
            self.peak = max(self.peak, self.closes[-1]) if self.peak else self.closes[-1]
        else:
            self.peak = 0
        if state.warming_up:
            return []
        if len(self.closes) < SCALP_WIN:
            return []

        close = self.closes[-1]
        zf = self._z(close, SCALP_WIN)
        zt = self._z(close, TREND_FAST_WIN)
        z60 = self._z(close, TREND_SLOW_WIN)

        holding = state.positions.get(SYMBOL) is not None
        order = None

        if holding:
            qty = self._held_qty(state)
            pnl_bp = self._pnl_bp(state, close)
            held = state.seq - self.opened_seq
            if self.sleeve == "trend":
                if pnl_bp is not None and (pnl_bp <= -TREND_STOP_BP
                                           or held >= TREND_HOLD_MAX):
                    order = self._sell(state, qty, None)
                elif self.peak > 0 and close * 10000 // self.peak - 10000 < -TRAIL_BP:
                    order = self._sell(state, qty, None)
                elif (state.seq < NO_BUY_AFTER
                        and self.trungs < TREND_RUNGS
                        and zt is not None
                        and zt < -(TREND_DIP_BP + TREND_STEP_BP * self.trungs)):
                    order = self._buy(state, TREND_RUNG, "trend")
            else:
                # Scalp-owned position (sleeve 'scalp', or unknown
                # after a missed fill: exit it like a scalp).
                if pnl_bp is not None and (pnl_bp <= -SCALP_STOP_BP
                                           or held >= SCALP_HOLD_MAX
                                           or pnl_bp >= SCALP_PROFIT_BP):
                    order = self._sell(state, qty, None)
                elif (self.sstage < len(SCALP_EXITS_BP)
                        and zf is not None and zf > SCALP_EXITS_BP[self.sstage]):
                    amt = qty // (len(SCALP_EXITS_BP) - self.sstage)
                    order = self._sell(state, amt, self.sstage)
                elif (state.seq < NO_BUY_AFTER and self.srungs < SCALP_RUNGS
                        and zf is not None and self._trend_up()
                        and zf < -(SCALP_DIP_BP + SCALP_STEP_BP * self.srungs)):
                    order = self._buy(state, SCALP_RUNG, "scalp")
                elif (zt is not None and self._trend_up()
                        and state.seq < NO_BUY_AFTER
                        and state.cash >= TREND_RUNG
                        and zt < -TREND_DIP_BP):
                    # A trend dip upgrades the whole position to trend.
                    order = self._buy(state, TREND_RUNG, "trend")
        else:
            if state.seq < NO_BUY_AFTER and state.seq >= self.cool_until:
                if (zt is not None and self._trend_up()
                        and state.cash >= TREND_RUNG and zt < -TREND_DIP_BP):
                    order = self._buy(state, TREND_RUNG, "trend")
                elif (zf is not None and self._trend_up()
                        and z60 is not None and z60 > 0
                        and zf < -SCALP_DIP_BP):
                    order = self._buy(state, SCALP_RUNG, "scalp")

        if order is None:
            return []
        sleeve = order.pop("_sleeve", "trend" if self.sleeve == "trend" else "scalp")
        stage = order.pop("_stage", None)
        if order["side"] == "buy":
            self.pending = ("buy", sleeve, None)
        else:
            self.pending = ("sell", self.sleeve, stage)
        return [order]


def on_hello(state):
    # No setup needed beyond the seed; randomness is never used.
    return None


makefun_bars.run(Bot().on_batch, on_hello=on_hello)
