import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from app.config import Settings, get_settings
from app.forecast.features import build_supervised_frame, chronological_split
from app.forecast.engine import load_closed_candles
from app.main import app
from app.utils.security import compute_signature


def _candles(count: int = 180) -> pd.DataFrame:
    times = pd.date_range("2024-12-01", periods=count, freq="15min", tz="UTC")
    close = 180.0 * np.exp(np.cumsum(0.0001 + np.sin(np.arange(count) / 7) * 0.0008))
    return pd.DataFrame({
        "open_time_utc": times.strftime("%Y-%m-%d %H:%M:%S.000"),
        "close_time_utc": (times + pd.Timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S.000"),
        "open_price": close * (1 - 0.0002),
        "high_price": close * 1.001,
        "low_price": close * 0.999,
        "close_price": close,
        "volume_base": 1000.0 + np.arange(count) * 2,
    })


def _sqlite_engine():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    with engine.begin() as conn:
        conn.execute(text("""CREATE TABLE market_ohlcv (
            asset_id INTEGER, exchange_code TEXT, timeframe TEXT, open_time_utc TEXT,
            close_time_utc TEXT, open_price REAL, high_price REAL, low_price REAL,
            close_price REAL, volume_base REAL, is_closed INTEGER
        )"""))
        conn.execute(text("""CREATE TABLE model_registry (
            id INTEGER PRIMARY KEY AUTOINCREMENT, model_code TEXT UNIQUE, model_family TEXT,
            algorithm_name TEXT, asset_id INTEGER, base_timeframe TEXT, horizon TEXT,
            feature_schema_version TEXT, hyperparams_json TEXT, status TEXT, last_trained_at_utc TEXT
        )"""))
        conn.execute(text("""CREATE TABLE model_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, model_id INTEGER, asset_id INTEGER, horizon TEXT,
            predicted_at_utc TEXT, target_time_utc TEXT, expires_at_utc TEXT, current_price REAL,
            forecast_median REAL, forecast_lower REAL, forecast_upper REAL,
            confidence_interval_level REAL, expected_return_pct REAL, prob_up REAL, prob_down REAL,
            prob_sideways REAL, expected_volatility REAL, predicted_regime TEXT, model_agreement REAL,
            data_quality_score REAL, availability_status TEXT, scenarios_json TEXT,
            feature_snapshot_hash TEXT, is_resolved INTEGER
        )"""))
    return engine


def test_features_and_labels_do_not_read_beyond_their_cutoff() -> None:
    candles = _candles(180)
    features, targets, all_features = build_supervised_frame(candles)
    changed = candles.copy()
    changed.loc[100:, "close_price"] *= 1.5
    changed.loc[100:, "high_price"] *= 1.5
    changed.loc[100:, "low_price"] *= 1.5
    changed_features, changed_targets, changed_all_features = build_supervised_frame(changed)

    pd.testing.assert_frame_equal(all_features.loc[:99], changed_all_features.loc[:99])
    pd.testing.assert_series_equal(targets.loc[features.index < 98], changed_targets.loc[changed_targets.index < 98])

    x_train, _, x_validation, _ = chronological_split(features, targets)
    assert x_train.index.max() < x_validation.index.min()
    assert features.index[-1] == len(candles) - 2
    assert all_features.index[-1] == len(candles) - 1


def test_candle_query_excludes_unclosed_and_post_cutoff_rows() -> None:
    engine = _sqlite_engine()
    cutoff = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = [
        (1, "binance", "15m", "2024-12-31 23:00:00.000", "2024-12-31 23:15:00.000", 1, 2, 0.5, 1, 10, 1),
        (1, "binance", "15m", "2024-12-31 23:15:00.000", "2025-01-01 00:15:00.000", 1, 2, 0.5, 1, 10, 1),
        (1, "binance", "15m", "2024-12-31 23:30:00.000", "2024-12-31 23:45:00.000", 1, 2, 0.5, 1, 10, 0),
    ]
    with engine.begin() as conn:
        conn.execute(text("""INSERT INTO market_ohlcv VALUES
            (:asset, :exchange, :timeframe, :open, :close, :o, :h, :l, :c, :volume, :closed)"""),
            [dict(zip(("asset", "exchange", "timeframe", "open", "close", "o", "h", "l", "c", "volume", "closed"), row)) for row in rows],
        )

    loaded = load_closed_candles(engine, 1, "binance", "15m", 20, cutoff)
    assert len(loaded) == 1
    assert loaded.iloc[0]["close_time_utc"] == "2024-12-31 23:15:00.000"


def test_signed_forecast_is_stored_before_target_time(monkeypatch) -> None:
    engine = _sqlite_engine()
    candles = _candles()
    with engine.begin() as conn:
        for row in candles.itertuples(index=False):
            conn.execute(text("""INSERT INTO market_ohlcv VALUES
                (1, 'binance', '15m', :open, :close, :o, :h, :l, :c, :volume, 1)"""), {
                "open": row.open_time_utc, "close": row.close_time_utc, "o": row.open_price,
                "h": row.high_price, "l": row.low_price, "c": row.close_price, "volume": row.volume_base,
            })

    from app.data import db as db_module
    import app.forecast.engine as forecast_engine

    monkeypatch.setattr(db_module, "get_db_engine", lambda: engine)
    monkeypatch.setattr(forecast_engine, "_predict_components", lambda _: {
        "mean": 0.0001, "sigma": 0.002, "model_probability": 0.56,
        "baseline_probability": 0.52, "diagnostics": [
            {"name": "rolling_baseline", "family": "statistical", "status": "available", "used": True},
            {"name": "LogisticRegression", "family": "ml_linear", "status": "available", "used": True},
            {"name": "ARIMA", "family": "statistical", "status": "available", "used": True},
            {"name": "RandomForest", "family": "ml_tree", "status": "available", "used": True},
        ],
        "training_samples": 120, "validation_samples": 30, "forecast_votes": [0.0001, 0.0002, 0.0],
    })
    app.dependency_overrides[get_settings] = lambda: Settings(
        quant_engine_token="test-token-12345",
        quant_engine_secret="test-secret-abcdef",
        max_clock_skew_sec=30,
    )
    client = TestClient(app)
    payload = {
        "asset_id": 1, "exchange_code": "binance", "timeframe": "15m",
        "horizons": ["1h", "7d"], "limit": 200, "as_of_utc": "2025-01-15T00:00:00Z",
    }
    body = json.dumps(payload, separators=(",", ":")).encode()
    timestamp = str(int(time.time()))
    path = "/api/v1/forecasts/generate"
    signature = compute_signature("test-secret-abcdef", timestamp, "POST", path, body)
    response = client.post(path, content=body, headers={
        "Authorization": "Bearer test-token-12345",
        "X-Engine-Timestamp": timestamp,
        "X-Engine-Signature": signature,
        "Content-Type": "application/json",
    })

    assert response.status_code == 200, response.text
    forecasts = response.json()["forecasts"]
    assert [row["horizon"] for row in forecasts] == ["1h", "7d"]
    assert all(row["predicted_at_utc"] < row["target_time_utc"] for row in forecasts)
    assert all(abs(row["prob_up"] + row["prob_down"] + row["prob_sideways"] - 1) < 1e-9 for row in forecasts)
    with engine.connect() as conn:
        stored = conn.execute(text("SELECT COUNT(*) FROM model_predictions")).scalar_one()
    assert stored == 2
