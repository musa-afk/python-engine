import platform
from datetime import datetime, timezone
from importlib.util import find_spec
from fastapi import APIRouter, Depends

from app.data.db import check_db_connection
from app.utils.security import verify_hmac_request

router = APIRouter(prefix="/api/v1", dependencies=[Depends(verify_hmac_request)])


@router.get("/health")
def health_check() -> dict:
    db_ok = False
    try:
        db_ok = check_db_connection()
    except Exception:
        db_ok = False

    return {
        "status": "ok",
        "service": "solana-quant-engine",
        "phase": 3,
        "python_version": platform.python_version(),
        "utc_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "database_connected": db_ok,
        "libraries": {
            "numpy_available": find_spec("numpy") is not None,
            "pandas_available": find_spec("pandas") is not None,
        },
    }
