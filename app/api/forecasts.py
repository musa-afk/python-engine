from datetime import datetime

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field

from app.forecast.engine import SUPPORTED_HORIZONS, generate_forecasts
from app.utils.security import verify_hmac_request

router = APIRouter(prefix="/api/v1/forecasts", dependencies=[Depends(verify_hmac_request)])


class GenerateForecastsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: int = Field(gt=0)
    exchange_code: str = Field(default="binance", min_length=2, max_length=32)
    timeframe: str = Field(default="15m", min_length=2, max_length=8)
    horizons: list[str] = Field(default_factory=lambda: list(SUPPORTED_HORIZONS), min_length=1, max_length=11)
    limit: int = Field(default=1500, ge=140, le=5000)
    as_of_utc: datetime | None = None


@router.post("/generate")
def generate_forecast_endpoint(req: GenerateForecastsRequest) -> dict:
    return generate_forecasts(req)

