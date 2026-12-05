"""Simplified configuration for AGDPM.
Loads values from environment variables with sensible defaults.
Used in tests and local development without requiring pydantic-settings.
"""
import os
from pathlib import Path
from typing import List

BASE_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BASE_DIR.parent

class Settings:
    APP_NAME: str = "AGDPM - Advanced Genetic Disorder Prediction Model"
    APP_VERSION: str = "1.0.0"
    SECRET_KEY: str = os.getenv("SECRET_KEY", "dev-only-change-this-secret-key-in-production-env")
    ALGORITHM: str = os.getenv("ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "120"))
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(BASE_DIR / 'agdpm.db').as_posix()}",
    )
    CORS_ORIGINS: str = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    ML_ARTIFACTS_DIR: str = os.getenv(
        "ML_ARTIFACTS_DIR",
        str(PROJECT_ROOT / "ml" / "artifacts"),
    )
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "5"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

def get_settings() -> Settings:
    return Settings()
