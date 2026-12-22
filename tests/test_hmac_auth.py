import time
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app
from app.utils.security import compute_signature


def override_settings() -> Settings:
    return Settings(
        quant_engine_token="test-token-12345",
        quant_engine_secret="test-secret-abcdef",
        max_clock_skew_sec=30,
    )


app.dependency_overrides[get_settings] = override_settings
client = TestClient(app)


def test_rejects_unauthenticated_health_request() -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 401


def test_rejects_expired_timestamp() -> None:
    old_ts = str(int(time.time()) - 120)
    sig = compute_signature("test-secret-abcdef", old_ts, "GET", "/api/v1/health", b"")
    resp = client.get(
        "/api/v1/health",
        headers={
            "Authorization": "Bearer test-token-12345",
            "X-Engine-Timestamp": old_ts,
            "X-Engine-Signature": sig,
        },
    )
    assert resp.status_code == 401
    assert "Expired" in resp.json()["detail"]


def test_rejects_tampered_signature() -> None:
    ts = str(int(time.time()))
    resp = client.get(
        "/api/v1/health",
        headers={
            "Authorization": "Bearer test-token-12345",
            "X-Engine-Timestamp": ts,
            "X-Engine-Signature": "0" * 64,
        },
    )
    assert resp.status_code == 401


def test_accepts_valid_hmac_signed_request() -> None:
    ts = str(int(time.time()))
    sig = compute_signature("test-secret-abcdef", ts, "GET", "/api/v1/health", b"")
    resp = client.get(
        "/api/v1/health",
        headers={
            "Authorization": "Bearer test-token-12345",
            "X-Engine-Timestamp": ts,
            "X-Engine-Signature": sig,
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "solana-quant-engine"


def test_settings_parses_ci4_dotted_env_file(tmp_path, monkeypatch) -> None:
    for var in (
        "QUANT_ENGINE_TOKEN",
        "QUANT_ENGINE_SECRET",
        "DB_NAME",
        "quant.engineToken",
        "quant.engineSecret",
        "database.default.database",
    ):
        monkeypatch.delenv(var, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "quant.engineToken = 'tok_from_ci4'\n"
        "quant.engineSecret = 'sec_from_ci4'\n"
        "database.default.database = solana_quant\n",
        encoding="utf-8",
    )
    cfg = Settings(_env_file=str(env_file))
    assert cfg.quant_engine_token == "tok_from_ci4"
    assert cfg.quant_engine_secret == "sec_from_ci4"
    assert cfg.db_name == "solana_quant"

