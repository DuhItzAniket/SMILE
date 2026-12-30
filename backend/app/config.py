"""Application settings loaded from environment variables (SMILE_*)."""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent

# Ephemeral per-process secret used ONLY in development/test when SMILE_SECRET_KEY is unset.
_DEV_EPHEMERAL_SECRET = secrets.token_urlsafe(48)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SMILE_", env_file=".env", extra="ignore")

    env: str = "development"  # development | test | production
    database_url: str = f"sqlite:///{BACKEND_ROOT / 'smile.db'}"
    secret_key: str = ""
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7
    max_failed_logins: int = 5
    lockout_minutes: int = 15
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://localhost:8080"
    default_jurisdiction: str = "GLOBAL"
    ai_mode: str = "active"  # active | shadow
    seed_demo: bool = True
    artifacts_dir: str = str(BACKEND_ROOT / "app" / "artifacts")

    @property
    def effective_secret_key(self) -> str:
        env_norm = self.env.strip().lower()
        key = self.secret_key.strip()
        if env_norm == "production":
            if len(key) < 32 or key.lower().startswith(("change-me", "changeme")):
                raise RuntimeError(
                    "SMILE_SECRET_KEY must be explicitly set to a strong secret (>= 32 chars, non-placeholder) in production. "
                    "Generate one with: openssl rand -base64 48"
                )
            return key
        return key if len(key) >= 16 else _DEV_EPHEMERAL_SECRET

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def demo_enabled(self) -> bool:
        return bool(self.seed_demo and self.env.strip().lower() != "production")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
