"""
Causal Technical Analysis Engine for Solana Quant Intelligence.

All calculations use strictly causal historical observations (<= bar t).
No future bars are ever accessed when computing values at bar t.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

TIMEFRAME_BARS_PER_YEAR: dict[str, float] = {
    "1m": 525_600.0,
    "3m": 175_200.0,
    "5m": 105_120.0,
    "15m": 35_040.0,
    "30m": 17_520.0,
    "1h": 8_760.0,
    "2h": 4_380.0,
    "4h": 2_190.0,
    "6h": 1_460.0,
    "12h": 730.0,
    "1d": 365.0,
    "1w": 52.0,
}


def _wilder_rma(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = _wilder_rma(gain, period)
    avg_loss = _wilder_rma(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Pure upside (avg_loss == 0 and avg_gain > 0) => 100; flat => 50
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi


def compute_true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.DataFrame:
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
    )

    tr = compute_true_range(high, low, close)
    atr = _wilder_rma(tr, period)
    plus_di = 100.0 * _wilder_rma(plus_dm, period) / atr.replace(0.0, np.nan)
    minus_di = 100.0 * _wilder_rma(minus_dm, period) / atr.replace(0.0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = _wilder_rma(dx.fillna(0.0), period)
    return pd.DataFrame({"adx": adx, "plus_di": plus_di, "minus_di": minus_di})


def compute_supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 10,
    multiplier: float = 3.0,
) -> tuple[pd.Series, pd.Series]:
    n = len(close)
    atr = _wilder_rma(compute_true_range(high, low, close), period).to_numpy(dtype=float)
    hl2 = ((high + low) / 2.0).to_numpy(dtype=float)
    c = close.to_numpy(dtype=float)

    upper_basic = hl2 + multiplier * atr
    lower_basic = hl2 - multiplier * atr

    final_upper = np.full(n, np.nan)
    final_lower = np.full(n, np.nan)
    st = np.full(n, np.nan)
    direction = np.full(n, np.nan)

    start = period
    if n <= start:
        return pd.Series(st, index=close.index), pd.Series(direction, index=close.index)

    final_upper[start] = upper_basic[start]
    final_lower[start] = lower_basic[start]
    direction[start] = 1.0 if c[start] >= hl2[start] else -1.0
    st[start] = final_lower[start] if direction[start] == 1.0 else final_upper[start]

    for i in range(start + 1, n):
        if np.isnan(atr[i]):
            continue
        if upper_basic[i] < final_upper[i - 1] or c[i - 1] > final_upper[i - 1]:
            final_upper[i] = upper_basic[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if lower_basic[i] > final_lower[i - 1] or c[i - 1] < final_lower[i - 1]:
            final_lower[i] = lower_basic[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == 1.0:
            if c[i] < final_lower[i]:
                direction[i] = -1.0
                st[i] = final_upper[i]
            else:
                direction[i] = 1.0
                st[i] = final_lower[i]
        else:
            if c[i] > final_upper[i]:
                direction[i] = 1.0
                st[i] = final_lower[i]
            else:
                direction[i] = -1.0
                st[i] = final_upper[i]

    return pd.Series(st, index=close.index), pd.Series(direction, index=close.index)


def compute_psar(
    high: pd.Series,
    low: pd.Series,
    step: float = 0.02,
    max_step: float = 0.20,
) -> pd.Series:
    n = len(high)
    if n < 2:
        return pd.Series(np.full(n, np.nan), index=high.index)

    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    psar = np.full(n, np.nan)

    bull = True
    af = step
    ep = h[0]
    psar[0] = l[0]

    for i in range(1, n):
        prev_psar = psar[i - 1]
        if bull:
            curr = prev_psar + af * (ep - prev_psar)
            if i >= 2:
                curr = min(curr, l[i - 1], l[i - 2])
            else:
                curr = min(curr, l[i - 1])
            if l[i] < curr:
                bull = False
                curr = ep
                ep = l[i]
                af = step
            else:
                if h[i] > ep:
                    ep = h[i]
                    af = min(af + step, max_step)
        else:
            curr = prev_psar + af * (ep - prev_psar)
            if i >= 2:
                curr = max(curr, h[i - 1], h[i - 2])
            else:
                curr = max(curr, h[i - 1])
            if h[i] > curr:
                bull = True
                curr = ep
                ep = h[i]
                af = step
            else:
                if l[i] < ep:
                    ep = l[i]
                    af = min(af + step, max_step)
        psar[i] = curr

    return pd.Series(psar, index=high.index)


def detect_candlestick_patterns(df: pd.DataFrame) -> list[list[str]]:
    n = len(df)
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)

    patterns_per_bar: list[list[str]] = [[] for _ in range(n)]

    for i in range(n):
        rng = max(h[i] - l[i], 1e-12)
        body = abs(c[i] - o[i])
        upper_wick = h[i] - max(o[i], c[i])
        lower_wick = min(o[i], c[i]) - l[i]
        is_bull = c[i] > o[i]
        is_bear = c[i] < o[i]
        tags = patterns_per_bar[i]

        # Single-bar patterns
        if body <= 0.10 * rng:
            tags.append("doji")

        if body >= 0.90 * rng:
            tags.append("bullish_marubozu" if is_bull else "bearish_marubozu")

        if body > 0 and lower_wick >= 2.0 * body and lower_wick >= 0.55 * rng and upper_wick <= 0.12 * rng:
            tags.append("hammer")

        if body > 0 and upper_wick >= 2.0 * body and upper_wick >= 0.55 * rng and lower_wick <= 0.12 * rng:
            tags.append("shooting_star")

        # Two-bar patterns
        if i >= 1:
            prev_bull = c[i - 1] > o[i - 1]
            prev_bear = c[i - 1] < o[i - 1]
            prev_body = abs(c[i - 1] - o[i - 1])

            if prev_bear and is_bull and o[i] <= c[i - 1] and c[i] >= o[i - 1]:
                tags.append("bullish_engulfing")
            if prev_bull and is_bear and o[i] >= c[i - 1] and c[i] <= o[i - 1]:
                tags.append("bearish_engulfing")

            if prev_body > 0 and body < prev_body:
                inside = max(o[i], c[i]) <= max(o[i - 1], c[i - 1]) and min(o[i], c[i]) >= min(o[i - 1], c[i - 1])
                if inside and prev_bear and is_bull:
                    tags.append("bullish_harami")
                elif inside and prev_bull and is_bear:
                    tags.append("bearish_harami")

        # Three-bar patterns
        if i >= 2:
            b0, b1, b2 = abs(c[i - 2] - o[i - 2]), abs(c[i - 1] - o[i - 1]), body
            r0 = max(h[i - 2] - l[i - 2], 1e-12)
            r1 = max(h[i - 1] - l[i - 1], 1e-12)
            mid0 = (o[i - 2] + c[i - 2]) / 2.0

            if (c[i - 2] < o[i - 2]) and b0 > 0.4 * r0 and b1 < 0.35 * r1 and is_bull and c[i] > mid0:
                tags.append("morning_star")
            if (c[i - 2] > o[i - 2]) and b0 > 0.4 * r0 and b1 < 0.35 * r1 and is_bear and c[i] < mid0:
                tags.append("evening_star")

            if (
                c[i - 2] > o[i - 2]
                and c[i - 1] > o[i - 1]
                and is_bull
                and c[i - 1] > c[i - 2]
                and c[i] > c[i - 1]
                and b0 > 0.5 * r0
                and b1 > 0.5 * r1
                and b2 > 0.5 * rng
            ):
                tags.append("three_white_soldiers")

            if (
                c[i - 2] < o[i - 2]
                and c[i - 1] < o[i - 1]
                and is_bear
                and c[i - 1] < c[i - 2]
                and c[i] < c[i - 1]
                and b0 > 0.5 * r0
                and b1 > 0.5 * r1
                and b2 > 0.5 * rng
            ):
                tags.append("three_black_crows")

    return patterns_per_bar


def compute_structure_summary(df: pd.DataFrame, atr_series: pd.Series, pivot_k: int = 3) -> dict[str, Any]:
    """
    Computes strictly causal price structure snapshot at the end of df.
    A pivot at index p is only confirmed once pivot_k subsequent bars have closed.
    """
    n = len(df)
    if n < (pivot_k * 2 + 5):
        return {"insufficient_data": True}

    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    o = df["open"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)
    times = df["open_time_utc"].astype(str).tolist()
    atr_vals = atr_series.to_numpy(dtype=float)

    swing_highs: list[dict[str, Any]] = []
    swing_lows: list[dict[str, Any]] = []

    for p in range(pivot_k, n - pivot_k):
        window_h = h[p - pivot_k : p + pivot_k + 1]
        window_l = l[p - pivot_k : p + pivot_k + 1]
        if h[p] == np.max(window_h):
            swing_highs.append({"idx": p, "price": round(float(h[p]), 6), "time": times[p]})
        if l[p] == np.min(window_l):
            swing_lows.append({"idx": p, "price": round(float(l[p]), 6), "time": times[p]})

    recent_sh = swing_highs[-6:]
    recent_sl = swing_lows[-6:]

    trend_structure = "neutral"
    if len(recent_sh) >= 2 and len(recent_sl) >= 2:
        hh = recent_sh[-1]["price"] > recent_sh[-2]["price"]
        hl = recent_sl[-1]["price"] > recent_sl[-2]["price"]
        lh = recent_sh[-1]["price"] < recent_sh[-2]["price"]
        ll = recent_sl[-1]["price"] < recent_sl[-2]["price"]
        if hh and hl:
            trend_structure = "HH_HL_bullish"
        elif lh and ll:
            trend_structure = "LH_LL_bearish"
        else:
            trend_structure = "mixed_range"

    last_close = float(c[-1])
    bos = None
    choch = None
    if len(recent_sh) >= 2 and last_close > recent_sh[-1]["price"]:
        if trend_structure == "LH_LL_bearish":
            choch = {"type": "bullish_choch", "level": recent_sh[-1]["price"]}
        else:
            bos = {"type": "bullish_bos", "level": recent_sh[-1]["price"]}
    elif len(recent_sl) >= 2 and last_close < recent_sl[-1]["price"]:
        if trend_structure == "HH_HL_bullish":
            choch = {"type": "bearish_choch", "level": recent_sl[-1]["price"]}
        else:
            bos = {"type": "bearish_bos", "level": recent_sl[-1]["price"]}

    # Equal highs / lows (liquidity pools within 0.15%)
    equal_highs = _find_equal_levels(recent_sh)
    equal_lows = _find_equal_levels(recent_sl)

    # Liquidity sweeps on trailing 5 bars
    sweeps: list[dict[str, Any]] = []
    if recent_sh and recent_sl:
        prior_sh = recent_sh[-1]["price"]
        prior_sl = recent_sl[-1]["price"]
        for i in range(max(0, n - 5), n):
            if h[i] > prior_sh and c[i] < prior_sh:
                sweeps.append({"type": "bearish_sweep_high", "level": prior_sh, "wick_high": round(float(h[i]), 6), "time": times[i]})
            if l[i] < prior_sl and c[i] > prior_sl:
                sweeps.append({"type": "bullish_sweep_low", "level": prior_sl, "wick_low": round(float(l[i]), 6), "time": times[i]})

    # Fair Value Gaps (last 60 bars)
    fvgs: list[dict[str, Any]] = []
    for i in range(max(2, n - 60), n):
        if l[i] > h[i - 2]:
            fvgs.append({"type": "bullish_fvg", "low": round(float(h[i - 2]), 6), "high": round(float(l[i]), 6), "time": times[i]})
        elif h[i] < l[i - 2]:
            fvgs.append({"type": "bearish_fvg", "low": round(float(h[i]), 6), "high": round(float(l[i - 2]), 6), "time": times[i]})

    # Order blocks (opposing candle before >1.5*ATR impulse)
    order_blocks: list[dict[str, Any]] = []
    for i in range(max(1, n - 80), n):
        atr_i = atr_vals[i]
        if math.isnan(atr_i) or atr_i <= 0:
            continue
        move = c[i] - o[i]
        if move > 1.5 * atr_i and c[i - 1] < o[i - 1]:
            order_blocks.append({"type": "bullish_ob", "low": round(float(l[i - 1]), 6), "high": round(float(h[i - 1]), 6), "time": times[i - 1]})
        elif move < -1.5 * atr_i and c[i - 1] > o[i - 1]:
            order_blocks.append({"type": "bearish_ob", "low": round(float(l[i - 1]), 6), "high": round(float(h[i - 1]), 6), "time": times[i - 1]})

    # Fibonacci levels from trailing 120-bar range
    win_start = max(0, n - 120)
    win_high = float(np.max(h[win_start:]))
    win_low = float(np.min(l[win_start:]))
    span = win_high - win_low
    fib = {
        "swing_high": round(win_high, 6),
        "swing_low": round(win_low, 6),
        "retrace_236": round(win_high - 0.236 * span, 6),
        "retrace_382": round(win_high - 0.382 * span, 6),
        "retrace_500": round(win_high - 0.500 * span, 6),
        "retrace_618": round(win_high - 0.618 * span, 6),
        "retrace_786": round(win_high - 0.786 * span, 6),
        "ext_1272": round(win_high + 0.272 * span, 6),
        "ext_1618": round(win_high + 0.618 * span, 6),
    }

    # Classic Pivot Points using prior bar
    ph, pl, pc = float(h[-2]), float(l[-2]), float(c[-2])
    pp = (ph + pl + pc) / 3.0
    pivots = {
        "P": round(pp, 6),
        "R1": round(2 * pp - pl, 6),
        "R2": round(pp + (ph - pl), 6),
        "S1": round(2 * pp - ph, 6),
        "S2": round(pp - (ph - pl), 6),
    }

    # Simple 20-bin Volume Profile over trailing 200 bars
    vp_start = max(0, n - 200)
    vp_low, vp_high = float(np.min(l[vp_start:])), float(np.max(h[vp_start:]))
    vp_poc = None
    vp_nodes: list[dict[str, float]] = []
    if vp_high > vp_low:
        edges = np.linspace(vp_low, vp_high, 21)
        typical = (h[vp_start:] + l[vp_start:] + c[vp_start:]) / 3.0
        vol_slice = v[vp_start:]
        bins = np.zeros(20)
        idx = np.clip(np.digitize(typical, edges) - 1, 0, 19)
        for bi, vol in zip(idx, vol_slice):
            bins[bi] += vol
        top_bins = np.argsort(bins)[::-1][:5]
        vp_poc = round(float((edges[top_bins[0]] + edges[top_bins[0] + 1]) / 2.0), 6)
        vp_nodes = [
            {
                "price_mid": round(float((edges[b] + edges[b + 1]) / 2.0), 6),
                "volume": round(float(bins[b]), 2),
            }
            for b in top_bins
        ]

    return {
        "trend_structure": trend_structure,
        "bos": bos,
        "choch": choch,
        "support_levels": sorted({s["price"] for s in recent_sl})[-4:],
        "resistance_levels": sorted({s["price"] for s in recent_sh})[:4],
        "swing_highs": recent_sh[-4:],
        "swing_lows": recent_sl[-4:],
        "equal_highs": equal_highs,
        "equal_lows": equal_lows,
        "liquidity_sweeps": sweeps[-5:],
        "fair_value_gaps": fvgs[-5:],
        "order_blocks": order_blocks[-5:],
        "fibonacci": fib,
        "pivots": pivots,
        "volume_profile": {"poc": vp_poc, "top_nodes": vp_nodes},
    }


def _find_equal_levels(pivots: list[dict[str, Any]], tolerance: float = 0.0015) -> list[float]:
    levels: list[float] = []
    for i in range(len(pivots)):
        for j in range(i + 1, len(pivots)):
            p1, p2 = pivots[i]["price"], pivots[j]["price"]
            if p1 > 0 and abs(p1 - p2) / p1 <= tolerance:
                levels.append(round((p1 + p2) / 2.0, 6))
    return sorted(set(levels))[-3:]


def compute_indicators_dataframe(df: pd.DataFrame, timeframe: str = "15m") -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Computes all required technical indicators from strictly closed OHLCV bars.
    Input df columns: open_time_utc, open, high, low, close, volume,
                      optional taker_buy_base_vol, taker_sell_base_vol.
    """
    work = df.copy().sort_values("open_time_utc").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        work[col] = work[col].astype(float)

    o, h, l, c, v = work["open"], work["high"], work["low"], work["close"], work["volume"]
    out = pd.DataFrame({"open_time_utc": work["open_time_utc"]})

    # Trend: SMAs & EMAs
    for p in (9, 20, 50, 100, 200):
        out[f"sma_{p}"] = c.rolling(p, min_periods=p).mean()
    for p in (9, 20, 21, 50, 100, 200):
        out[f"ema_{p}"] = c.ewm(span=p, adjust=False, min_periods=p).mean()

    # Session VWAP (UTC calendar-day reset) & Anchored VWAP (from start of slice)
    tp = (h + l + c) / 3.0
    tp_vol = tp * v
    dates = pd.to_datetime(work["open_time_utc"], utc=True).dt.date
    cum_tpv_day = tp_vol.groupby(dates).cumsum()
    cum_vol_day = v.groupby(dates).cumsum().replace(0.0, np.nan)
    out["vwap"] = cum_tpv_day / cum_vol_day
    out["anchored_vwap"] = tp_vol.cumsum() / v.cumsum().replace(0.0, np.nan)

    # Ichimoku Cloud (causal components stored at bar t)
    tenkan = (h.rolling(9, min_periods=9).max() + l.rolling(9, min_periods=9).min()) / 2.0
    kijun = (h.rolling(26, min_periods=26).max() + l.rolling(26, min_periods=26).min()) / 2.0
    senkou_a_curr = (tenkan + kijun) / 2.0
    senkou_b_curr = (h.rolling(52, min_periods=52).max() + l.rolling(52, min_periods=52).min()) / 2.0
    out["ichimoku_tenkan"] = tenkan
    out["ichimoku_kijun"] = kijun
    out["ichimoku_senkou_a"] = senkou_a_curr
    out["ichimoku_senkou_b"] = senkou_b_curr

    # ADX, Supertrend, Parabolic SAR
    adx_df = compute_adx(h, l, c, 14)
    out["adx_14"] = adx_df["adx"]
    st_val, st_dir = compute_supertrend(h, l, c, 10, 3.0)
    out["supertrend_val"] = st_val
    out["supertrend_dir"] = st_dir
    out["psar"] = compute_psar(h, l, 0.02, 0.20)

    # Momentum
    for p in (7, 14, 21):
        out[f"rsi_{p}"] = compute_rsi(c, p)

    ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd_line = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_line"] = macd_line
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_line - macd_signal

    rsi14 = out["rsi_14"]
    rsi_min = rsi14.rolling(14, min_periods=14).min()
    rsi_max = rsi14.rolling(14, min_periods=14).max()
    stoch_rsi = ((rsi14 - rsi_min) / (rsi_max - rsi_min).replace(0.0, np.nan)) * 100.0
    out["stoch_k"] = stoch_rsi.rolling(3, min_periods=3).mean()
    out["stoch_d"] = out["stoch_k"].rolling(3, min_periods=3).mean()

    out["roc_14"] = (c / c.shift(14) - 1.0) * 100.0
    out["momentum_10"] = c - c.shift(10)

    tp_sma20 = tp.rolling(20, min_periods=20).mean()
    tp_mad20 = tp.rolling(20, min_periods=20).apply(lambda arr: np.mean(np.abs(arr - np.mean(arr))), raw=True)
    out["cci_20"] = (tp - tp_sma20) / (0.015 * tp_mad20.replace(0.0, np.nan))

    hh14 = h.rolling(14, min_periods=14).max()
    ll14 = l.rolling(14, min_periods=14).min()
    out["williams_r_14"] = ((hh14 - c) / (hh14 - ll14).replace(0.0, np.nan)) * -100.0

    # Volatility
    tr = compute_true_range(h, l, c)
    atr14 = _wilder_rma(tr, 14)
    out["atr_14"] = atr14

    log_ret = np.log(c / c.shift(1))
    bars_yr = TIMEFRAME_BARS_PER_YEAR.get(timeframe, 365.0)
    out["realized_vol_20"] = log_ret.rolling(20, min_periods=20).std()
    out["hist_vol_30"] = log_ret.rolling(30, min_periods=30).std() * math.sqrt(bars_yr)

    natr = atr14 / c.replace(0.0, np.nan)
    vol_pct = natr.rolling(252, min_periods=30).rank(pct=True) * 100.0
    out["vol_percentile"] = vol_pct
    out["vol_regime_state"] = np.where(
        vol_pct.isna(),
        None,
        np.where(vol_pct < 25.0, "contraction", np.where(vol_pct > 75.0, "expansion", "normal")),
    )

    bb_mid = c.rolling(20, min_periods=20).mean()
    bb_std = c.rolling(20, min_periods=20).std(ddof=0)
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std

    kelt_mid = c.ewm(span=20, adjust=False, min_periods=20).mean()
    out["keltner_upper"] = kelt_mid + 2.0 * atr14
    out["keltner_lower"] = kelt_mid - 2.0 * atr14

    out["donchian_upper"] = h.rolling(20, min_periods=20).max()
    out["donchian_lower"] = l.rolling(20, min_periods=20).min()

    # Volume indicators
    sign = np.sign(c.diff().fillna(0.0))
    out["obv"] = (sign * v).cumsum()

    raw_mf = tp * v
    tp_diff = tp.diff()
    pos_mf = raw_mf.where(tp_diff > 0, 0.0).rolling(14, min_periods=14).sum()
    neg_mf = raw_mf.where(tp_diff < 0, 0.0).rolling(14, min_periods=14).sum()
    mfr = pos_mf / neg_mf.replace(0.0, np.nan)
    mfi = 100.0 - (100.0 / (1.0 + mfr))
    mfi = mfi.where(~((neg_mf == 0.0) & (pos_mf > 0.0)), 100.0)
    out["mfi_14"] = mfi

    hl_span = (h - l).replace(0.0, np.nan)
    mfm = ((c - l) - (h - c)) / hl_span
    mfv = mfm.fillna(0.0) * v
    out["cmf_20"] = mfv.rolling(20, min_periods=20).sum() / v.rolling(20, min_periods=20).sum().replace(0.0, np.nan)

    # True taker volume delta only when exchange provides taker buy/sell columns
    if "taker_buy_base_vol" in work.columns and "taker_sell_base_vol" in work.columns:
        tb = pd.to_numeric(work["taker_buy_base_vol"], errors="coerce")
        ts = pd.to_numeric(work["taker_sell_base_vol"], errors="coerce")
        vd = tb - ts
        out["volume_delta"] = vd
        out["cvd"] = vd.cumsum()
        out["taker_buy_sell_ratio"] = tb / ts.replace(0.0, np.nan)
    else:
        out["volume_delta"] = np.nan
        out["cvd"] = np.nan
        out["taker_buy_sell_ratio"] = np.nan

    out["rel_volume_20"] = v / v.rolling(20, min_periods=20).mean().replace(0.0, np.nan)

    # Candlestick patterns & structure
    patterns = detect_candlestick_patterns(work)
    out["candlestick_patterns"] = patterns
    structure = compute_structure_summary(work, atr14, pivot_k=3)

    return out, structure
