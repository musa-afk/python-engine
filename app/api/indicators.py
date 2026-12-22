import json
import math
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text

from app.data.db import get_db_engine
from app.indicators.engine import compute_indicators_dataframe
from app.utils.security import verify_hmac_request

router = APIRouter(prefix="/api/v1/indicators", dependencies=[Depends(verify_hmac_request)])


class ComputeIndicatorsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: int = Field(gt=0)
    exchange_code: str = Field(default="binance", min_length=2, max_length=32)
    timeframe: str = Field(min_length=2, max_length=8)
    limit: int = Field(default=600, ge=30, le=2500)


def _clean_num(val: Any, ndigits: int = 8) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, ndigits)
    except (TypeError, ValueError):
        return None


@router.post("/compute")
def compute_and_store_indicators(req: ComputeIndicatorsRequest) -> dict[str, Any]:
    engine = get_db_engine()

    query = text(
        """
        SELECT open_time_utc, open_price AS `open`, high_price AS `high`,
               low_price AS `low`, close_price AS `close`, volume_base AS `volume`,
               taker_buy_base_vol, taker_sell_base_vol
        FROM market_ohlcv
        WHERE asset_id = :asset_id
          AND exchange_code = :exchange_code
          AND timeframe = :timeframe
          AND is_closed = 1
        ORDER BY open_time_utc DESC
        LIMIT :limit
        """
    )

    with engine.connect() as conn:
        rows = conn.execute(
            query,
            {
                "asset_id": req.asset_id,
                "exchange_code": req.exchange_code,
                "timeframe": req.timeframe,
                "limit": req.limit,
            },
        ).mappings().all()

    if len(rows) < 30:
        raise HTTPException(
            status_code=422,
            detail=f"Need at least 30 closed bars to compute indicators (found {len(rows)}).",
        )

    df = pd.DataFrame(rows).sort_values("open_time_utc").reset_index(drop=True)
    ind_df, structure = compute_indicators_dataframe(df, timeframe=req.timeframe)

    records: list[dict[str, Any]] = []
    last_idx = len(ind_df) - 1

    for idx, row in ind_df.iterrows():
        ichi_obj = {
            "tenkan": _clean_num(row["ichimoku_tenkan"], 6),
            "kijun": _clean_num(row["ichimoku_kijun"], 6),
            "senkou_a": _clean_num(row["ichimoku_senkou_a"], 6),
            "senkou_b": _clean_num(row["ichimoku_senkou_b"], 6),
        }
        has_ichi = any(v is not None for v in ichi_obj.values())
        patterns = row["candlestick_patterns"]

        records.append(
            {
                "asset_id": req.asset_id,
                "exchange_code": req.exchange_code,
                "timeframe": req.timeframe,
                "candle_open_time_utc": row["open_time_utc"],
                "sma_9": _clean_num(row["sma_9"], 8),
                "sma_20": _clean_num(row["sma_20"], 8),
                "sma_50": _clean_num(row["sma_50"], 8),
                "sma_100": _clean_num(row["sma_100"], 8),
                "sma_200": _clean_num(row["sma_200"], 8),
                "ema_9": _clean_num(row["ema_9"], 8),
                "ema_20": _clean_num(row["ema_20"], 8),
                "ema_21": _clean_num(row["ema_21"], 8),
                "ema_50": _clean_num(row["ema_50"], 8),
                "ema_100": _clean_num(row["ema_100"], 8),
                "ema_200": _clean_num(row["ema_200"], 8),
                "vwap": _clean_num(row["vwap"], 8),
                "anchored_vwap": _clean_num(row["anchored_vwap"], 8),
                "adx_14": _clean_num(row["adx_14"], 6),
                "supertrend_val": _clean_num(row["supertrend_val"], 8),
                "supertrend_dir": int(row["supertrend_dir"]) if _clean_num(row["supertrend_dir"]) is not None else None,
                "psar": _clean_num(row["psar"], 8),
                "ichimoku_json": json.dumps(ichi_obj) if has_ichi else None,
                "rsi_7": _clean_num(row["rsi_7"], 6),
                "rsi_14": _clean_num(row["rsi_14"], 6),
                "rsi_21": _clean_num(row["rsi_21"], 6),
                "macd_line": _clean_num(row["macd_line"], 8),
                "macd_signal": _clean_num(row["macd_signal"], 8),
                "macd_hist": _clean_num(row["macd_hist"], 8),
                "stoch_k": _clean_num(row["stoch_k"], 6),
                "stoch_d": _clean_num(row["stoch_d"], 6),
                "roc_14": _clean_num(row["roc_14"], 6),
                "momentum_10": _clean_num(row["momentum_10"], 8),
                "cci_20": _clean_num(row["cci_20"], 6),
                "williams_r_14": _clean_num(row["williams_r_14"], 6),
                "atr_14": _clean_num(row["atr_14"], 8),
                "realized_vol_20": _clean_num(row["realized_vol_20"], 8),
                "hist_vol_30": _clean_num(row["hist_vol_30"], 8),
                "vol_percentile": _clean_num(row["vol_percentile"], 4),
                "vol_regime_state": row["vol_regime_state"] if row["vol_regime_state"] in ("contraction", "normal", "expansion") else None,
                "bb_upper": _clean_num(row["bb_upper"], 8),
                "bb_mid": _clean_num(row["bb_mid"], 8),
                "bb_lower": _clean_num(row["bb_lower"], 8),
                "keltner_upper": _clean_num(row["keltner_upper"], 8),
                "keltner_lower": _clean_num(row["keltner_lower"], 8),
                "donchian_upper": _clean_num(row["donchian_upper"], 8),
                "donchian_lower": _clean_num(row["donchian_lower"], 8),
                "obv": _clean_num(row["obv"], 6),
                "mfi_14": _clean_num(row["mfi_14"], 6),
                "cmf_20": _clean_num(row["cmf_20"], 6),
                "volume_delta": _clean_num(row["volume_delta"], 8),
                "cvd": _clean_num(row["cvd"], 8),
                "rel_volume_20": _clean_num(row["rel_volume_20"], 6),
                "taker_buy_sell_ratio": _clean_num(row["taker_buy_sell_ratio"], 6),
                "structure_json": json.dumps(structure) if idx == last_idx else None,
                "candlestick_patterns_json": json.dumps(patterns) if patterns else None,
            }
        )

    upsert_sql = text(
        """
        INSERT INTO market_indicators (
            asset_id, exchange_code, timeframe, candle_open_time_utc,
            sma_9, sma_20, sma_50, sma_100, sma_200,
            ema_9, ema_20, ema_21, ema_50, ema_100, ema_200,
            vwap, anchored_vwap, adx_14, supertrend_val, supertrend_dir, psar, ichimoku_json,
            rsi_7, rsi_14, rsi_21, macd_line, macd_signal, macd_hist,
            stoch_k, stoch_d, roc_14, momentum_10, cci_20, williams_r_14,
            atr_14, realized_vol_20, hist_vol_30, vol_percentile, vol_regime_state,
            bb_upper, bb_mid, bb_lower, keltner_upper, keltner_lower,
            donchian_upper, donchian_lower,
            obv, mfi_14, cmf_20, volume_delta, cvd, rel_volume_20, taker_buy_sell_ratio,
            structure_json, candlestick_patterns_json, computed_at_utc
        ) VALUES (
            :asset_id, :exchange_code, :timeframe, :candle_open_time_utc,
            :sma_9, :sma_20, :sma_50, :sma_100, :sma_200,
            :ema_9, :ema_20, :ema_21, :ema_50, :ema_100, :ema_200,
            :vwap, :anchored_vwap, :adx_14, :supertrend_val, :supertrend_dir, :psar, :ichimoku_json,
            :rsi_7, :rsi_14, :rsi_21, :macd_line, :macd_signal, :macd_hist,
            :stoch_k, :stoch_d, :roc_14, :momentum_10, :cci_20, :williams_r_14,
            :atr_14, :realized_vol_20, :hist_vol_30, :vol_percentile, :vol_regime_state,
            :bb_upper, :bb_mid, :bb_lower, :keltner_upper, :keltner_lower,
            :donchian_upper, :donchian_lower,
            :obv, :mfi_14, :cmf_20, :volume_delta, :cvd, :rel_volume_20, :taker_buy_sell_ratio,
            :structure_json, :candlestick_patterns_json, UTC_TIMESTAMP(3)
        )
        ON DUPLICATE KEY UPDATE
            sma_9 = VALUES(sma_9), sma_20 = VALUES(sma_20), sma_50 = VALUES(sma_50),
            sma_100 = VALUES(sma_100), sma_200 = VALUES(sma_200),
            ema_9 = VALUES(ema_9), ema_20 = VALUES(ema_20), ema_21 = VALUES(ema_21),
            ema_50 = VALUES(ema_50), ema_100 = VALUES(ema_100), ema_200 = VALUES(ema_200),
            vwap = VALUES(vwap), anchored_vwap = VALUES(anchored_vwap),
            adx_14 = VALUES(adx_14), supertrend_val = VALUES(supertrend_val),
            supertrend_dir = VALUES(supertrend_dir), psar = VALUES(psar),
            ichimoku_json = VALUES(ichimoku_json),
            rsi_7 = VALUES(rsi_7), rsi_14 = VALUES(rsi_14), rsi_21 = VALUES(rsi_21),
            macd_line = VALUES(macd_line), macd_signal = VALUES(macd_signal), macd_hist = VALUES(macd_hist),
            stoch_k = VALUES(stoch_k), stoch_d = VALUES(stoch_d), roc_14 = VALUES(roc_14),
            momentum_10 = VALUES(momentum_10), cci_20 = VALUES(cci_20), williams_r_14 = VALUES(williams_r_14),
            atr_14 = VALUES(atr_14), realized_vol_20 = VALUES(realized_vol_20),
            hist_vol_30 = VALUES(hist_vol_30), vol_percentile = VALUES(vol_percentile),
            vol_regime_state = VALUES(vol_regime_state),
            bb_upper = VALUES(bb_upper), bb_mid = VALUES(bb_mid), bb_lower = VALUES(bb_lower),
            keltner_upper = VALUES(keltner_upper), keltner_lower = VALUES(keltner_lower),
            donchian_upper = VALUES(donchian_upper), donchian_lower = VALUES(donchian_lower),
            obv = VALUES(obv), mfi_14 = VALUES(mfi_14), cmf_20 = VALUES(cmf_20),
            volume_delta = VALUES(volume_delta), cvd = VALUES(cvd),
            rel_volume_20 = VALUES(rel_volume_20), taker_buy_sell_ratio = VALUES(taker_buy_sell_ratio),
            structure_json = VALUES(structure_json),
            candlestick_patterns_json = VALUES(candlestick_patterns_json),
            computed_at_utc = UTC_TIMESTAMP(3)
        """
    )

    with engine.begin() as conn:
        for i in range(0, len(records), 200):
            conn.execute(upsert_sql, records[i : i + 200])

    latest = records[-1]
    return {
        "status": "ok",
        "asset_id": req.asset_id,
        "timeframe": req.timeframe,
        "bars_processed": len(records),
        "latest_candle_utc": str(latest["candle_open_time_utc"]),
        "latest_summary": {
            "ema_9": latest["ema_9"],
            "ema_20": latest["ema_20"],
            "ema_50": latest["ema_50"],
            "ema_200": latest["ema_200"],
            "rsi_14": latest["rsi_14"],
            "macd_hist": latest["macd_hist"],
            "adx_14": latest["adx_14"],
            "atr_14": latest["atr_14"],
            "vol_regime_state": latest["vol_regime_state"],
            "supertrend_dir": latest["supertrend_dir"],
            "trend_structure": structure.get("trend_structure"),
        },
    }
