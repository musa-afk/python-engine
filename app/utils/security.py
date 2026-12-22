import hashlib
import hmac
import time
from fastapi import Depends, HTTPException, Request, status

from app.config import Settings, get_settings


def compute_signature(secret: str, timestamp: str, method: str, path: str, body: bytes) -> str:
    body_digest = hashlib.sha256(body).hexdigest()
    canonical = f"{timestamp}\n{method.upper()}\n{path}\n{body_digest}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()


async def verify_hmac_request(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    if not settings.quant_engine_token or not settings.quant_engine_secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Quant engine authentication credentials are not configured.",
        )

    auth_header = request.headers.get("authorization", "")
    expected_auth = f"Bearer {settings.quant_engine_token}"
    if not hmac.compare_digest(auth_header, expected_auth):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid bearer token.")

    ts_header = request.headers.get("x-engine-timestamp", "")
    sig_header = request.headers.get("x-engine-signature", "")
    if not ts_header.isdigit() or not sig_header:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing HMAC signature headers.")

    req_ts = int(ts_header)
    if abs(int(time.time()) - req_ts) > settings.max_clock_skew_sec:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Expired request timestamp.")

    body = await request.body()
    expected_sig = compute_signature(
        secret=settings.quant_engine_secret,
        timestamp=ts_header,
        method=request.method,
        path=request.url.path,
        body=body,
    )
    if not hmac.compare_digest(sig_header.lower(), expected_sig.lower()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid HMAC signature.")
