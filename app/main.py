from fastapi import FastAPI

from app.api.health import router as health_router
from app.api.forecasts import router as forecasts_router
from app.api.indicators import router as indicators_router

app = FastAPI(
    title="Solana Quant Intelligence Engine",
    version="0.3.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

app.include_router(health_router)
app.include_router(indicators_router)
app.include_router(forecasts_router)
