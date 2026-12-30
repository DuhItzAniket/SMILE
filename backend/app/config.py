"""Application settings loaded from environment variables (SMILE_*)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SMILE_", env_file=".env", extra="ignore")

    env: str = "development"  # development | test | production
    database_url: str = f"sqlite:///{BACKEND_ROOT / 'smile2.db'}"
    secret_key: str = "dev-only-change-smile-secret-key-in-production-2026"
    access_token_expire_minutes: int = 720  # 12 hours
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173"
    default_jurisdiction: str = "GLOBAL"
    ai_mode: str = "active"  # active | shadow
    seed_demo: bool = True
    artifacts_dir: str = str(BACKEND_ROOT / "app" / "artifacts")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
