from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_SCHEMA_VERSION = "returns-ohlcv-v1"
FEATURE_COLUMNS = [
    "return_1", "return_3", "return_6", "return_12",
    "volatility_12", "volatility_48", "range_pct", "body_pct",
    "volume_change_1", "volume_zscore_30",
]


def build_supervised_frame(candles: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build features known at each candle close and the next-close return label."""
    frame = candles.copy().reset_index(drop=True)
    close = pd.to_numeric(frame["close_price"], errors="coerce")
    high = pd.to_numeric(frame["high_price"], errors="coerce")
    low = pd.to_numeric(frame["low_price"], errors="coerce")
    open_price = pd.to_numeric(frame["open_price"], errors="coerce")
    volume = pd.to_numeric(frame["volume_base"], errors="coerce").fillna(0.0)

    log_close = np.log(close.where(close > 0))
    returns = log_close.diff()
    features = pd.DataFrame(index=frame.index)
    for lag in (1, 3, 6, 12):
        features[f"return_{lag}"] = log_close.diff(lag)
    features["volatility_12"] = returns.rolling(12, min_periods=6).std()
    features["volatility_48"] = returns.rolling(48, min_periods=12).std()
    features["range_pct"] = (high - low) / close.replace(0, np.nan)
    features["body_pct"] = (close - open_price) / open_price.replace(0, np.nan)
    features["volume_change_1"] = np.log1p(volume).diff()
    vol_mean = volume.rolling(30, min_periods=10).mean()
    vol_std = volume.rolling(30, min_periods=10).std().replace(0, np.nan)
    features["volume_zscore_30"] = (volume - vol_mean) / vol_std

    targets = returns.shift(-1).rename("next_return")
    clean_features = features.replace([np.inf, -np.inf], np.nan)
    valid = clean_features.notna().all(axis=1) & targets.notna()
    return clean_features.loc[valid].copy(), targets.loc[valid].copy(), clean_features


def chronological_split(
    features: pd.DataFrame,
    targets: pd.Series,
    validation_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Split samples in time order; never shuffle observations."""
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be between 0.05 and 0.5")
    cut = int(len(features) * (1.0 - validation_fraction))
    cut = max(1, min(len(features) - 1, cut))
    return features.iloc[:cut], targets.iloc[:cut], features.iloc[cut:], targets.iloc[cut:]

