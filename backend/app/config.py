from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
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
    # Safe defaults as of Day 17; Day 19 sets the measured few-step/noise values.
    num_inference_steps: int = Field(default=8, ge=1)
    history_noise_std: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    # "auto" follows checkpoint metadata (consistency students set their sampler).
    refinement_sampler: Literal["auto", "ddim", "consistency"] = "auto"
    # Depth path: RTX 4060 CUDA deployment (Week 3 Day 17 GO, GPU-only).
    depth_model_id: str = "depth-anything/DA3METRIC-LARGE"
    depth_device: str = "cuda"
    depth_target_long_side: int = Field(default=1280, ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
