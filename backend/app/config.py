from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="WORLDFORGE_")

    app_name: str = "worldforge-backend"
    version: str = "0.1.0"
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    host: str = "127.0.0.1"
    port: int = 8000
    uploads_dir: Path = Path("backend/uploads")
    dit_checkpoint: Path | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
