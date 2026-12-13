"""Runtime settings for the API, loaded from environment variables / ``.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from astana_price.config import MODELS_DIR


class Settings(BaseSettings):
    """Service settings. Every field can be overridden with an ``APS_`` env variable."""

    model_config = SettingsConfigDict(env_prefix="APS_", env_file=".env", extra="ignore")

    models_dir: Path = MODELS_DIR
    cors_origins: str = "*"
    log_level: str = "INFO"
    host: str = "0.0.0.0"  # noqa: S104 - intended inside a container
    port: int = 8000

    @property
    def cors_origin_list(self) -> list[str]:
        """Comma-separated ``cors_origins`` parsed into a list."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached settings."""
    return Settings()
