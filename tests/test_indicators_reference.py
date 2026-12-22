import numpy as np
import pandas as pd
import pytest

from app.indicators.engine import (
    compute_indicators_dataframe,
    compute_rsi,
    compute_true_range,
    detect_candlestick_patterns,
)


def _synthetic_ohlcv(n: int = 260) -> pd.DataFrame:
    times = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    # Deterministic smooth uptrend with gentle wave oscillation
    idx = np.arange(n, dtype=float)
    close = 100.0 + 0.15 * idx + 2.0 * np.sin(idx / 6.0)
    open_ = np.roll(close, 1)
    open_[0] = close[0] - 0.1
    high = np.maximum(open_, close) + 0.6
    low = np.minimum(open_, close) - 0.6
    vol = 1000.0 + 150.0 * np.cos(idx / 4.0)
    taker_buy = vol * 0.58
    taker_sell = vol - taker_buy

    return pd.DataFrame(
        {
            "open_time_utc": times.strftime("%Y-%m-%d %H:%M:%S.000"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "taker_buy_base_vol": taker_buy,
            "taker_sell_base_vol": taker_sell,
        }
    )


def test_sma_ema_bollinger_macd_reference_values() -> None:
    df = _synthetic_ohlcv(260)
    ind, structure = compute_indicators_dataframe(df, timeframe="15m")

    c = df["close"]
    expected_sma20 = c.rolling(20).mean().iloc[-1]
    expected_ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean().iloc[-1]
    expected_bb_mid = expected_sma20
    expected_bb_std = c.rolling(20).std(ddof=0).iloc[-1]

    assert ind["sma_20"].iloc[-1] == pytest.approx(expected_sma20, rel=1e-9)
    assert ind["ema_20"].iloc[-1] == pytest.approx(expected_ema20, rel=1e-9)
    assert ind["bb_mid"].iloc[-1] == pytest.approx(expected_bb_mid, rel=1e-9)
    assert ind["bb_upper"].iloc[-1] == pytest.approx(expected_bb_mid + 2.0 * expected_bb_std, rel=1e-9)
    assert ind["bb_lower"].iloc[-1] == pytest.approx(expected_bb_mid - 2.0 * expected_bb_std, rel=1e-9)

    ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    expected_macd = (ema12 - ema26).iloc[-1]
    assert ind["macd_line"].iloc[-1] == pytest.approx(expected_macd, rel=1e-9)

    assert ind["cvd"].iloc[-1] == pytest.approx((df["taker_buy_base_vol"] - df["taker_sell_base_vol"]).sum(), rel=1e-9)
    assert ind["taker_buy_sell_ratio"].iloc[-1] == pytest.approx(0.58 / 0.42, rel=1e-6)
    assert "fibonacci" in structure and "pivots" in structure and "volume_profile" in structure
    assert structure["fibonacci"]["swing_high"] > structure["fibonacci"]["swing_low"]


def test_rsi_bounds_and_monotone_edge_cases() -> None:
    rising = pd.Series(np.linspace(10.0, 40.0, 40))
    rsi_up = compute_rsi(rising, 14)
    assert rsi_up.iloc[-1] == pytest.approx(100.0, abs=1e-6)

    flat = pd.Series(np.full(40, 25.0))
    rsi_flat = compute_rsi(flat, 14)
    assert rsi_flat.iloc[-1] == pytest.approx(50.0, abs=1e-6)

    df = _synthetic_ohlcv(100)
    ind, _ = compute_indicators_dataframe(df, "1h")
    assert 0.0 <= ind["rsi_14"].iloc[-1] <= 100.0
    assert 0.0 <= ind["mfi_14"].iloc[-1] <= 100.0
    assert -100.0 <= ind["williams_r_14"].iloc[-1] <= 0.0


def test_true_range_and_no_lookahead_invariance() -> None:
    df = _synthetic_ohlcv(220)
    tr = compute_true_range(df["high"], df["low"], df["close"])
    assert tr.iloc[1] == pytest.approx(
        max(
            df["high"].iloc[1] - df["low"].iloc[1],
            abs(df["high"].iloc[1] - df["close"].iloc[0]),
            abs(df["low"].iloc[1] - df["close"].iloc[0]),
        )
    )

    # Perturb future bars after index 180 and verify bar 180 indicators stay identical (strict causality)
    df_perturbed = df.copy()
    df_perturbed.loc[181:, ["open", "high", "low", "close"]] *= 2.5

    ind_a, _ = compute_indicators_dataframe(df, "15m")
    ind_b, _ = compute_indicators_dataframe(df_perturbed, "15m")

    for col in ["sma_50", "ema_21", "rsi_14", "macd_line", "atr_14", "bb_upper", "adx_14", "vwap", "obv", "cvd"]:
        assert ind_a[col].iloc[180] == pytest.approx(ind_b[col].iloc[180], rel=1e-12)


def test_candlestick_patterns_detect_known_shapes() -> None:
    df = pd.DataFrame(
        [
            {"open": 100.0, "high": 101.0, "low": 94.0, "close": 95.0},   # 0 bear
            {"open": 94.5, "high": 102.0, "low": 94.0, "close": 101.5},   # 1 bullish engulfing
            {"open": 101.0, "high": 101.2, "low": 95.0, "close": 100.8},  # 2 hammer (tiny body, long lower wick)
            {"open": 100.0, "high": 105.0, "low": 95.0, "close": 100.1},  # 3 doji
            {"open": 100.0, "high": 110.0, "low": 100.0, "close": 110.0}, # 4 bullish marubozu
        ]
    )
    pats = detect_candlestick_patterns(df)
    assert "bullish_engulfing" in pats[1]
    assert "hammer" in pats[2]
    assert "doji" in pats[3]
    assert "bullish_marubozu" in pats[4]


def test_missing_taker_columns_yield_nan_not_zero() -> None:
    df = _synthetic_ohlcv(80).drop(columns=["taker_buy_base_vol", "taker_sell_base_vol"])
    ind, _ = compute_indicators_dataframe(df, "15m")
    assert ind["volume_delta"].isna().all()
    assert ind["cvd"].isna().all()
    assert ind["taker_buy_sell_ratio"].isna().all()
