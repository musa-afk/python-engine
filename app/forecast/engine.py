from __future__ import annotations

import hashlib
import json
import math
import re
import warnings
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.forecast.features import FEATURE_SCHEMA_VERSION, build_supervised_frame, chronological_split

SUPPORTED_HORIZONS = ("1m", "3m", "5m", "15m", "30m", "1h", "4h", "12h", "24h", "3d", "7d")
_TIMEFRAME_RE = re.compile(r"^(\d+)([mhd])$")


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _duration_minutes(value: str) -> float:
    match = _TIMEFRAME_RE.fullmatch(value)
    if not match or int(match.group(1)) <= 0:
        raise HTTPException(status_code=422, detail=f"Unsupported timeframe or horizon: {value}.")
    return int(match.group(1)) * {"m": 1, "h": 60, "d": 1440}[match.group(2)]


def _utc_datetime(value: Any) -> datetime:
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _db_time(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def load_closed_candles(
    engine: Engine, asset_id: int, exchange_code: str, timeframe: str, limit: int, as_of_utc: datetime
) -> pd.DataFrame:
    """Read finalized bars whose close was observable at the requested cutoff."""
    query = text(
        """SELECT open_time_utc, close_time_utc, open_price, high_price, low_price,
                  close_price, volume_base
           FROM market_ohlcv
           WHERE asset_id = :asset_id AND exchange_code = :exchange_code
             AND timeframe = :timeframe AND is_closed = 1
             AND close_time_utc <= :as_of_utc
           ORDER BY close_time_utc DESC LIMIT :limit"""
    )
    with engine.connect() as conn:
        rows = conn.execute(query, {
            "asset_id": asset_id, "exchange_code": exchange_code, "timeframe": timeframe,
            "as_of_utc": _db_time(as_of_utc), "limit": limit,
        }).mappings().all()
    return pd.DataFrame(rows).sort_values("close_time_utc").reset_index(drop=True) if rows else pd.DataFrame()


def _safe_component(name: str, family: str, action: Any, diagnostics: list[dict[str, Any]]) -> Any:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = action()
        diagnostics.append({"name": name, "family": family, "status": "available", "used": True})
        return value
    except Exception as exc:
        diagnostics.append({
            "name": name, "family": family, "status": "skipped", "used": False,
            "reason": f"{type(exc).__name__}: {str(exc)[:180]}",
        })
        return None


def _kalman_mean(returns: np.ndarray) -> float:
    variance = max(float(np.var(returns)), 1e-12)
    process_var, observation_var = variance * 0.05, variance * 0.95
    state, state_var = 0.0, variance
    for observed in returns:
        predicted_var = state_var + process_var
        gain = predicted_var / (predicted_var + observation_var)
        state += gain * (float(observed) - state)
        state_var = (1.0 - gain) * predicted_var
    return float(state)


def _fit_arima(series: np.ndarray) -> tuple[float, float]:
    from statsmodels.tsa.arima.model import ARIMA

    fit = ARIMA(series, order=(1, 0, 1), trend="c").fit()
    if not bool(getattr(fit, "mle_retvals", {}).get("converged", True)):
        raise RuntimeError("ARIMA did not converge.")
    return float(np.asarray(fit.forecast(1))[0]), float(np.std(fit.resid[-96:], ddof=1))


def _fit_sarima(series: np.ndarray) -> tuple[float, float]:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    fit = SARIMAX(
        series, order=(1, 0, 1), seasonal_order=(1, 0, 0, 12), trend="c",
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False, maxiter=60)
    if not bool(getattr(fit, "mle_retvals", {}).get("converged", True)):
        raise RuntimeError("SARIMA did not converge.")
    return float(np.asarray(fit.forecast(1))[0]), float(np.std(fit.resid[-96:], ddof=1))


def _fit_ets(series: np.ndarray) -> tuple[float, float]:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    fit = ExponentialSmoothing(series, trend=None, seasonal=None, initialization_method="estimated").fit(optimized=True)
    return float(np.asarray(fit.forecast(1))[0]), float(np.std(fit.resid[-96:], ddof=1))


def _fit_arch(series: np.ndarray, name: str) -> tuple[float, float]:
    from arch import arch_model

    kwargs: dict[str, Any] = {
        "p": 1, "q": 1, "mean": "AR", "lags": 1,
        "vol": "EGARCH" if name == "EGARCH" else "GARCH", "dist": "t", "rescale": False,
    }
    if name == "GJR-GARCH":
        kwargs["o"] = 1
    fit = arch_model(series * 100.0, **kwargs).fit(disp="off", show_warning=False, update_freq=0)
    if int(getattr(fit, "convergence_flag", 0)) != 0:
        raise RuntimeError(f"{name} did not converge.")
    forecast = fit.forecast(horizon=1, reindex=False)
    mu = float(forecast.mean.iloc[-1, 0]) / 100.0
    sigma = math.sqrt(max(float(forecast.variance.iloc[-1, 0]), 1e-12)) / 100.0
    return mu, sigma


def _fit_hmm(series: np.ndarray) -> tuple[float, float]:
    from hmmlearn.hmm import GaussianHMM

    model = GaussianHMM(n_components=2, covariance_type="diag", n_iter=100, random_state=17, min_covar=1e-8)
    observations = series.reshape(-1, 1)
    model.fit(observations)
    history = list(model.monitor_.history)
    has_large_likelihood_drop = len(history) > 1 and history[-1] < history[-2] - 1e-3
    if not bool(model.monitor_.converged) or has_large_likelihood_drop:
        raise RuntimeError("HMM did not converge.")
    filtered = model.predict_proba(observations)[-1]
    next_state_prob = filtered @ model.transmat_
    state_means = model.means_.reshape(-1)
    state_vars = model.covars_.reshape(-1)
    mean = float(next_state_prob @ state_means)
    variance = float(next_state_prob @ (state_vars + np.square(state_means - mean)))
    return mean, math.sqrt(max(variance, 1e-12))


def _statistical_forecasts(returns: np.ndarray, diagnostics: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
    forecasts: list[float] = []
    volatilities: list[float] = []
    recent = returns[-min(96, len(returns)):]
    forecasts.append(float(np.mean(recent)))
    volatilities.append(max(float(np.std(recent, ddof=1)), 1e-6))
    diagnostics.append({"name": "rolling_baseline", "family": "statistical", "status": "available", "used": True})

    def add(name: str, factory: Any) -> None:
        result = _safe_component(name, "statistical", factory, diagnostics)
        if result is not None:
            forecasts.append(float(result[0]))
            volatilities.append(max(float(result[1]), 1e-6))

    series = returns[-min(1200, len(returns)):]
    add("ARIMA", lambda: _fit_arima(series))
    add("SARIMA", lambda: _fit_sarima(series))
    add("ETS", lambda: _fit_ets(series))
    add("Kalman", lambda: (_kalman_mean(series), float(np.std(series[-96:], ddof=1))))
    add("HMM", lambda: _fit_hmm(series))
    for name in ("GARCH", "EGARCH", "GJR-GARCH"):
        add(name, lambda model_name=name: _fit_arch(series, model_name))
    return forecasts, volatilities


def _train_classifiers(
    features: pd.DataFrame,
    targets: pd.Series,
    latest_features: pd.DataFrame,
    diagnostics: list[dict[str, Any]],
) -> tuple[list[tuple[float, float]], float]:
    x_train, y_train, x_val, y_val = chronological_split(features, targets)
    y_train_class = (y_train > 0).astype(int)
    y_val_class = (y_val > 0).astype(int)
    baseline = float(y_train_class.mean())
    predictions: list[tuple[float, float]] = []

    try:
        from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        models: list[tuple[str, str, Any]] = [
            ("LogisticRegression", "ml_linear", make_pipeline(
                SimpleImputer(), StandardScaler(),
                LogisticRegression(max_iter=400, class_weight="balanced", random_state=17),
            )),
            ("RandomForest", "ml_tree", make_pipeline(
                SimpleImputer(),
                RandomForestClassifier(
                    n_estimators=120, max_depth=5, min_samples_leaf=5,
                    class_weight="balanced_subsample", n_jobs=1, random_state=17,
                ),
            )),
            ("SVM", "ml_svm", make_pipeline(
                SimpleImputer(), StandardScaler(),
                SVC(C=0.5, kernel="rbf", probability=True, class_weight="balanced", random_state=17),
            )),
            ("GBDT", "ml_tree", make_pipeline(
                SimpleImputer(),
                GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.04, random_state=17),
            )),
        ]
    except Exception as exc:
        diagnostics.append({
            "name": "scikit-learn", "family": "ml", "status": "skipped", "used": False,
            "reason": f"{type(exc).__name__}: {str(exc)[:150]}",
        })
        return predictions, baseline

    try:
        from xgboost import XGBClassifier

        models.append(("XGBoost", "ml_tree", make_pipeline(
            SimpleImputer(),
            XGBClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.04, subsample=0.8,
                colsample_bytree=0.8, eval_metric="logloss", n_jobs=1, random_state=17,
            ),
        )))
    except Exception as exc:
        diagnostics.append({
            "name": "XGBoost", "family": "ml_tree", "status": "skipped", "used": False,
            "reason": f"{type(exc).__name__}: {str(exc)[:120]}",
        })
    try:
        from lightgbm import LGBMClassifier

        models.append(("LightGBM", "ml_tree", make_pipeline(
            SimpleImputer(),
            LGBMClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.04,
                verbosity=-1, n_jobs=1, random_state=17,
            ),
        )))
    except Exception as exc:
        diagnostics.append({
            "name": "LightGBM", "family": "ml_tree", "status": "skipped", "used": False,
            "reason": f"{type(exc).__name__}: {str(exc)[:120]}",
        })

    for name, family, model in models:
        def fit_and_score(m: Any = model) -> tuple[float, float]:
            m.fit(x_train, y_train_class)
            val_probability = np.asarray(m.predict_proba(x_val)[:, 1], dtype=float)
            brier = float(np.mean(np.square(val_probability - y_val_class.to_numpy())))
            # Validation is scored before refitting. For the live prediction, use
            # every label already observable at the cutoff, including that OOS block.
            m.fit(features, (targets > 0).astype(int))
            latest_probability = float(m.predict_proba(latest_features)[:, 1][0])
            return latest_probability, brier

        result = _safe_component(name, family, fit_and_score, diagnostics)
        if result is not None:
            probability, brier = result
            predictions.append((probability, max(0.05, min(1.0, 1.0 - brier))))
            diagnostics[-1].update({
                "validation_brier": round(brier, 6),
                "validation_samples": len(y_val),
            })

    _try_torch_benchmark(x_train, y_train_class, x_val, y_val_class, latest_features, baseline, predictions, diagnostics)
    return predictions, baseline


def _try_torch_benchmark(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    latest_features: pd.DataFrame,
    baseline: float,
    predictions: list[tuple[float, float]],
    diagnostics: list[dict[str, Any]],
) -> None:
    try:
        import torch
        from torch import nn
    except Exception:
        diagnostics.append({
            "name": "PyTorch MLP", "family": "deep_learning", "status": "skipped",
            "used": False, "reason": "optional dependency unavailable",
        })
        return
    if len(x_train) < 400 or len(x_val) < 40:
        diagnostics.append({
            "name": "PyTorch MLP", "family": "deep_learning", "status": "skipped",
            "used": False, "reason": "needs at least 400 training and 40 validation samples",
        })
        return

    def benchmark() -> tuple[float, float, bool, float]:
        torch.manual_seed(17)
        torch.set_num_threads(1)
        train_x = np.nan_to_num(x_train.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        val_x = np.nan_to_num(x_val.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        latest_x = np.nan_to_num(latest_features.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        mean, scale = train_x.mean(axis=0), train_x.std(axis=0)
        scale[scale < 1e-6] = 1.0
        train_x, val_x, latest_x = [(arr - mean) / scale for arr in (train_x, val_x, latest_x)]
        tx = torch.tensor(train_x)
        ty = torch.tensor(y_train.to_numpy(dtype=np.float32).reshape(-1, 1))
        vx = torch.tensor(val_x)
        model = nn.Sequential(nn.Linear(train_x.shape[1], 16), nn.ReLU(), nn.Dropout(0.15), nn.Linear(16, 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.004, weight_decay=0.001)
        loss_fn = nn.BCEWithLogitsLoss()
        for _ in range(24):
            model.train()
            for start in range(0, len(tx), 64):
                optimizer.zero_grad()
                loss = loss_fn(model(tx[start:start + 64]), ty[start:start + 64])
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            val_prob = torch.sigmoid(model(vx)).numpy().reshape(-1)
            last_prob = float(torch.sigmoid(model(torch.tensor(latest_x))).item())
        y_val_np = y_val.to_numpy(dtype=float)
        brier = float(np.mean(np.square(val_prob - y_val_np)))
        baseline_brier = float(np.mean(np.square(y_val_np - baseline)))
        challenger_scores = [
            float(item["validation_brier"])
            for item in diagnostics
            if item.get("used") and item.get("validation_brier") is not None
        ]
        gate_reference = min([baseline_brier, *challenger_scores])
        return last_prob, brier, brier < gate_reference, gate_reference

    result = _safe_component("PyTorch MLP", "deep_learning", benchmark, diagnostics)
    if result is None:
        return
    probability, brier, passed, gate_reference = result
    diagnostics[-1].update({
        "validation_brier": round(brier, 6),
        "gate_reference_brier": round(gate_reference, 6),
        "promotion_gate_passed": passed,
    })
    if passed:
        predictions.append((probability, max(0.05, min(1.0, 1.0 - brier))))
    else:
        diagnostics[-1].update({"status": "rejected_by_validation_gate", "used": False})


def _predict_components(candles: pd.DataFrame) -> dict[str, Any]:
    features, targets, all_features = build_supervised_frame(candles)
    if len(features) < 80:
        raise HTTPException(status_code=422, detail=f"Need at least 80 leakage-safe training samples (found {len(features)}).")
    latest_candidates = all_features.dropna()
    if latest_candidates.empty or latest_candidates.index[-1] != len(candles) - 1:
        raise HTTPException(status_code=422, detail="Latest closed candle does not have a complete feature vector.")

    diagnostics: list[dict[str, Any]] = []
    returns = np.log(candles["close_price"].astype(float)).diff().dropna().to_numpy(dtype=float)
    means, vols = _statistical_forecasts(returns, diagnostics)
    stat_mean = float(np.median(np.asarray(means, dtype=float)))
    stat_sigma = max(
        float(np.median(np.asarray(vols, dtype=float))),
        float(np.std(returns[-96:], ddof=1)),
        1e-6,
    )
    # The supervised frame omits the final candle because it has no known next-close
    # label. Thus every training target is observable by the cutoff.
    latest = latest_candidates.iloc[[-1]][features.columns]
    probabilities, baseline = _train_classifiers(features, targets, latest, diagnostics)
    if probabilities:
        model_prob = sum(prob * weight for prob, weight in probabilities) / sum(weight for _, weight in probabilities)
        model_probability = float(np.clip(model_prob, 0.02, 0.98))
    else:
        model_probability = float(np.clip(_normal_cdf(stat_mean / stat_sigma), 0.02, 0.98))
    return {
        "mean": stat_mean,
        "sigma": stat_sigma,
        "model_probability": model_probability,
        "baseline_probability": float(np.clip(baseline, 0.02, 0.98)),
        "diagnostics": diagnostics,
        "training_samples": len(features),
        "validation_samples": int(max(1, round(len(features) * 0.2))),
        "forecast_votes": means,
    }


def _normalized_probabilities(mean: float, sigma: float, model_probability: float, scale: float) -> tuple[float, float, float]:
    horizon_sigma = min(max(sigma * math.sqrt(max(scale, 1e-8)), 1e-8), 0.75)
    drift_bound = min(0.75, max(0.01, 3.0 * horizon_sigma))
    horizon_mean = max(-drift_bound, min(drift_bound, mean * scale))
    threshold = max(0.001, horizon_sigma * 0.15)
    p_down = _normal_cdf((-threshold - horizon_mean) / horizon_sigma)
    p_side = _normal_cdf((threshold - horizon_mean) / horizon_sigma) - p_down
    p_up_normal = max(0.0, 1.0 - p_down - p_side)
    p = min(0.98, max(0.02, model_probability))
    log_odds = math.log(p / (1.0 - p)) * math.sqrt(max(scale, 1e-8))
    p_up_classifier = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, log_odds))))
    p_up = 0.65 * p_up_normal + 0.35 * p_up_classifier
    remaining = max(1e-9, 1.0 - p_up)
    down_side = p_down + p_side
    p_down = (1.0 - p_up) * p_down / down_side if down_side > 0 else remaining / 2.0
    p_side = 1.0 - p_up - p_down
    return p_up, p_down, p_side


def generate_forecasts(req: Any, engine: Engine | None = None) -> dict[str, Any]:
    from app.data.db import get_db_engine

    db = engine or get_db_engine()
    supported_timeframes = {"1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"}
    if req.timeframe not in supported_timeframes:
        raise HTTPException(status_code=422, detail="Unsupported base timeframe.")
    if any(horizon not in SUPPORTED_HORIZONS for horizon in req.horizons):
        raise HTTPException(status_code=422, detail="One or more forecast horizons are unsupported.")
    requested_as_of = _utc_datetime(req.as_of_utc) if req.as_of_utc else datetime.now(timezone.utc)
    candles = load_closed_candles(db, req.asset_id, req.exchange_code, req.timeframe, req.limit, requested_as_of)
    if len(candles) < 140:
        raise HTTPException(status_code=422, detail=f"Need at least 140 closed candles through as_of_utc (found {len(candles)}).")

    candle_time = _utc_datetime(candles.iloc[-1]["close_time_utc"])
    prediction_time = candle_time
    current_price = float(candles.iloc[-1]["close_price"])
    prediction = _predict_components(candles)
    diagnostics = prediction["diagnostics"]
    successful_components = sum(1 for item in diagnostics if item.get("used"))
    availability = "available" if successful_components >= 4 else "degraded"
    votes = [1 if value > 0 else -1 if value < 0 else 0 for value in prediction["forecast_votes"]]
    model_direction = 1 if prediction["mean"] > 0 else -1 if prediction["mean"] < 0 else 0
    agreement = sum(1 for vote in votes if vote == model_direction) / max(1, len(votes))

    _, _, all_features = build_supervised_frame(candles)
    latest_features = all_features.iloc[-1].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_dict()
    snapshot_payload = {
        "schema": FEATURE_SCHEMA_VERSION,
        "candle_close_time_utc": _db_time(candle_time),
        "features": {key: round(float(value), 12) for key, value in latest_features.items()},
    }
    snapshot_hash = hashlib.sha256(
        json.dumps(snapshot_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    rows: list[dict[str, Any]] = []
    for horizon in dict.fromkeys(req.horizons):
        minutes = _duration_minutes(horizon)
        scale = minutes / _duration_minutes(req.timeframe)
        scaled_sigma = min(max(prediction["sigma"] * math.sqrt(max(scale, 1e-8)), 1e-8), 0.75)
        drift_bound = min(0.75, max(0.01, 3.0 * scaled_sigma))
        scaled_mean = max(-drift_bound, min(drift_bound, prediction["mean"] * scale))
        median = current_price * math.exp(max(-10.0, min(10.0, scaled_mean)))
        bound = 1.2815515655446004 * scaled_sigma
        lower = current_price * math.exp(max(-10.0, min(10.0, scaled_mean - bound)))
        upper = current_price * math.exp(max(-10.0, min(10.0, scaled_mean + bound)))
        p_up, p_down, p_side = _normalized_probabilities(
            prediction["mean"], prediction["sigma"], prediction["model_probability"], scale,
        )
        target_time = prediction_time + timedelta(minutes=minutes)
        rows.append({
            "horizon": horizon,
            "predicted_at_utc": _db_time(prediction_time),
            "target_time_utc": _db_time(target_time),
            "expires_at_utc": _db_time(target_time + timedelta(minutes=minutes)),
            "current_price": current_price,
            "forecast_median": median,
            "forecast_lower": lower,
            "forecast_upper": upper,
            "expected_return_pct": (math.exp(max(-10.0, min(10.0, scaled_mean))) - 1.0) * 100.0,
            "prob_up": p_up,
            "prob_down": p_down,
            "prob_sideways": p_side,
            "expected_volatility": scaled_sigma,
            "predicted_regime": "bullish" if p_up >= 0.55 else "bearish" if p_down >= 0.55 else "sideways",
            "model_agreement": agreement,
            "data_quality_score": min(1.0, (len(candles) / 500.0) * 0.6 + min(successful_components / 10.0, 1.0) * 0.4),
            "availability_status": availability,
            "scenarios_json": json.dumps({
                "feature_schema": FEATURE_SCHEMA_VERSION,
                "training_samples": prediction["training_samples"],
                "validation_samples": prediction["validation_samples"],
                "models": diagnostics,
                "quantiles": {"lower": 0.10, "median": 0.50, "upper": 0.90},
                "interval_calibration": "normal approximation from trailing one-step residual volatility",
            }, separators=(",", ":")),
            "feature_snapshot_hash": snapshot_hash,
        })

    stored = _persist_forecasts(db, req, rows, diagnostics)
    return {
        "status": "ok",
        "asset_id": req.asset_id,
        "exchange_code": req.exchange_code,
        "timeframe": req.timeframe,
        "as_of_utc": _db_time(prediction_time),
        "current_price": current_price,
        "forecasts": stored,
        "model_diagnostics": diagnostics,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "training_samples": prediction["training_samples"],
        "validation_samples": prediction["validation_samples"],
    }


def _persist_forecasts(engine: Engine, req: Any, rows: list[dict[str, Any]], diagnostics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with engine.begin() as conn:
        for row in rows:
            model_code = f"forecast_{req.asset_id}_{req.timeframe}_{row['horizon']}_v1"[:64]
            existing = conn.execute(
                text("SELECT id FROM model_registry WHERE model_code = :model_code"),
                {"model_code": model_code},
            ).first()
            params = json.dumps({"feature_schema": FEATURE_SCHEMA_VERSION, "component_count": len(diagnostics)})
            if existing:
                model_id = int(existing[0])
                conn.execute(text(
                    "UPDATE model_registry SET last_trained_at_utc = :trained, hyperparams_json = :params WHERE id = :id"
                ), {"trained": row["predicted_at_utc"], "params": params, "id": model_id})
            else:
                insert = conn.execute(text(
                    """INSERT INTO model_registry
                       (model_code, model_family, algorithm_name, asset_id, base_timeframe,
                        horizon, feature_schema_version, hyperparams_json, status, last_trained_at_utc)
                       VALUES (:code, 'ensemble', 'walk_forward_quantile_ensemble', :asset_id,
                               :timeframe, :horizon, :schema, :params, 'candidate', :trained)"""
                ), {
                    "code": model_code, "asset_id": req.asset_id, "timeframe": req.timeframe,
                    "horizon": row["horizon"], "schema": FEATURE_SCHEMA_VERSION,
                    "params": params, "trained": row["predicted_at_utc"],
                })
                model_id = int(insert.lastrowid)

            prediction_insert = conn.execute(text(
                """INSERT INTO model_predictions
                   (model_id, asset_id, horizon, predicted_at_utc, target_time_utc, expires_at_utc,
                    current_price, forecast_median, forecast_lower, forecast_upper,
                    confidence_interval_level, expected_return_pct, prob_up, prob_down, prob_sideways,
                    expected_volatility, predicted_regime, model_agreement, data_quality_score,
                    availability_status, scenarios_json, feature_snapshot_hash, is_resolved)
                   VALUES
                   (:model_id, :asset_id, :horizon, :predicted_at_utc, :target_time_utc, :expires_at_utc,
                    :current_price, :forecast_median, :forecast_lower, :forecast_upper,
                    0.80, :expected_return_pct, :prob_up, :prob_down, :prob_sideways,
                    :expected_volatility, :predicted_regime, :model_agreement, :data_quality_score,
                    :availability_status, :scenarios_json, :feature_snapshot_hash, 0)"""
            ), {**row, "model_id": model_id, "asset_id": req.asset_id})
            result_row = {key: value for key, value in row.items() if key not in {"scenarios_json", "feature_snapshot_hash"}}
            result_row.update({"id": int(prediction_insert.lastrowid), "model_id": model_id, "model_code": model_code})
            results.append(result_row)
    return results

