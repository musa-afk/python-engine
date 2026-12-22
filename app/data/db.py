from urllib.parse import quote_plus
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from app.config import Settings, get_settings

_engine_cache: Engine | None = None


def get_db_engine(settings: Settings | None = None) -> Engine:
    global _engine_cache
    if settings is not None:
        return _build_engine(settings)
    if _engine_cache is None:
        _engine_cache = _build_engine(get_settings())
    return _engine_cache


def _build_engine(cfg: Settings) -> Engine:
    user = quote_plus(cfg.db_user)
    pw = quote_plus(cfg.db_password)
    url = f"mysql+pymysql://{user}:{pw}@{cfg.db_host}:{cfg.db_port}/{cfg.db_name}?charset=utf8mb4"
    return create_engine(url, pool_pre_ping=True, pool_recycle=1800, future=True)


def check_db_connection(engine: Engine | None = None) -> bool:
    eng = engine or get_db_engine()
    with eng.connect() as conn:
        res = conn.execute(text("SELECT 1")).scalar()
        return res == 1
