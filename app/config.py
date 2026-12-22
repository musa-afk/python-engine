from functools import lru_cache
from pathlib import Path
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_ENV) if ROOT_ENV.exists() else None,
        extra="ignore",
    )

    quant_engine_token: str = Field(
        default="",
        validation_alias=AliasChoices("QUANT_ENGINE_TOKEN", "quant.engineToken"),
    )
    quant_engine_secret: str = Field(
        default="",
        validation_alias=AliasChoices("QUANT_ENGINE_SECRET", "quant.engineSecret"),
    )
    db_host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices("DB_HOST", "database.default.hostname"),
    )
    db_port: int = Field(
        default=3306,
        validation_alias=AliasChoices("DB_PORT", "database.default.port"),
    )
    db_name: str = Field(
        default="solana_quant",
        validation_alias=AliasChoices("DB_NAME", "database.default.database"),
    )
    db_user: str = Field(
        default="root",
        validation_alias=AliasChoices("DB_USER", "database.default.username"),
    )
    db_password: str = Field(
        default="",
        validation_alias=AliasChoices("DB_PASSWORD", "database.default.password"),
    )
    max_clock_skew_sec: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()
