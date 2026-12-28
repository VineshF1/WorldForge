"""Day 17 tests: backend DiT step/noise settings validation and wiring."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import backend.app.main as main_module
from backend.app.config import Settings, get_settings
from backend.app.refinement import RefinementPairingError


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_dit_settings_default_to_8_steps_and_noise_off(monkeypatch):
    monkeypatch.delenv("WORLDFORGE_NUM_INFERENCE_STEPS", raising=False)
    monkeypatch.delenv("WORLDFORGE_HISTORY_NOISE_STD", raising=False)
    monkeypatch.delenv("WORLDFORGE_REFINEMENT_SAMPLER", raising=False)

    settings = Settings()

    assert settings.num_inference_steps == 8
    assert settings.history_noise_std == 0.0
    assert settings.refinement_sampler == "auto"


def test_dit_settings_env_overrides(monkeypatch):
    monkeypatch.setenv("WORLDFORGE_NUM_INFERENCE_STEPS", "4")
    monkeypatch.setenv("WORLDFORGE_HISTORY_NOISE_STD", "0.05")
    monkeypatch.setenv("WORLDFORGE_REFINEMENT_SAMPLER", "consistency")

    settings = get_settings()

    assert settings.num_inference_steps == 4
    assert settings.history_noise_std == 0.05
    assert settings.refinement_sampler == "consistency"


@pytest.mark.parametrize("value", ["", "euler", "DDIM", "auto "])
def test_invalid_refinement_sampler_env_is_rejected(monkeypatch, value):
    monkeypatch.setenv("WORLDFORGE_REFINEMENT_SAMPLER", value)

    with pytest.raises(ValidationError):
        Settings()


def test_depth_settings_default_to_da3_metric_large_on_cuda(monkeypatch):
    monkeypatch.delenv("WORLDFORGE_DEPTH_MODEL_ID", raising=False)
    monkeypatch.delenv("WORLDFORGE_DEPTH_DEVICE", raising=False)
    monkeypatch.delenv("WORLDFORGE_DEPTH_TARGET_LONG_SIDE", raising=False)

    settings = Settings()

    assert settings.depth_model_id == "depth-anything/DA3METRIC-LARGE"
    assert settings.depth_device == "cuda"
    assert settings.depth_target_long_side == 1280


def test_depth_settings_env_overrides(monkeypatch):
    monkeypatch.setenv(
        "WORLDFORGE_DEPTH_MODEL_ID", "depth-anything/Depth-Anything-V2-Small-hf"
    )
    monkeypatch.setenv("WORLDFORGE_DEPTH_DEVICE", "cuda:1")
    monkeypatch.setenv("WORLDFORGE_DEPTH_TARGET_LONG_SIDE", "1920")

    settings = get_settings()

    assert settings.depth_model_id == "depth-anything/Depth-Anything-V2-Small-hf"
    assert settings.depth_device == "cuda:1"
    assert settings.depth_target_long_side == 1920


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_invalid_depth_target_long_side_env_is_rejected(monkeypatch, value):
    monkeypatch.setenv("WORLDFORGE_DEPTH_TARGET_LONG_SIDE", value)

    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "abc"])
def test_invalid_num_inference_steps_env_is_rejected(monkeypatch, value):
    monkeypatch.delenv("WORLDFORGE_HISTORY_NOISE_STD", raising=False)
    monkeypatch.setenv("WORLDFORGE_NUM_INFERENCE_STEPS", value)

    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf", "-inf", "abc"])
def test_invalid_history_noise_std_env_is_rejected(monkeypatch, value):
    monkeypatch.delenv("WORLDFORGE_NUM_INFERENCE_STEPS", raising=False)
    monkeypatch.setenv("WORLDFORGE_HISTORY_NOISE_STD", value)

    with pytest.raises(ValidationError):
        Settings()


def test_lifespan_preload_uses_configured_dit_settings(tmp_path, monkeypatch):
    checkpoint = tmp_path / "dit_hm3d.pt"
    checkpoint.write_bytes(b"unused")
    monkeypatch.setenv("WORLDFORGE_DIT_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("WORLDFORGE_NUM_INFERENCE_STEPS", "3")
    monkeypatch.setenv("WORLDFORGE_HISTORY_NOISE_STD", "0.05")
    monkeypatch.setenv("WORLDFORGE_REFINEMENT_SAMPLER", "consistency")
    get_settings.cache_clear()
    captured: dict[str, object] = {}
    preloaded: list[bool] = []

    class SpyRefiner:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def preload(self) -> None:
            preloaded.append(True)

    monkeypatch.setattr(main_module, "HoleRefiner", SpyRefiner)

    with TestClient(main_module.app):
        pass

    assert captured == {
        "checkpoint_path": checkpoint,
        "num_inference_steps": 3,
        "history_noise_std": 0.05,
        "sampler": "consistency",
    }
    assert preloaded == [True]


def test_lifespan_preload_uses_paired_student_env_config(tmp_path, monkeypatch):
    checkpoint = tmp_path / "dit_hm3d_cd.pt"
    checkpoint.write_bytes(b"unused")
    monkeypatch.setenv("WORLDFORGE_DIT_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("WORLDFORGE_NUM_INFERENCE_STEPS", "4")
    monkeypatch.setenv("WORLDFORGE_HISTORY_NOISE_STD", "0.0")
    monkeypatch.setenv("WORLDFORGE_REFINEMENT_SAMPLER", "auto")
    get_settings.cache_clear()
    captured: dict[str, object] = {}
    preloaded: list[bool] = []

    class SpyRefiner:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def preload(self) -> None:
            preloaded.append(True)

    monkeypatch.setattr(main_module, "HoleRefiner", SpyRefiner)

    with TestClient(main_module.app):
        pass

    assert captured == {
        "checkpoint_path": checkpoint,
        "num_inference_steps": 4,
        "history_noise_std": 0.0,
        "sampler": "auto",
    }
    assert preloaded == [True]


def test_lifespan_rejects_mispaired_refinement_config(tmp_path, monkeypatch):
    checkpoint = tmp_path / "dit_hm3d_cd.pt"
    checkpoint.write_bytes(b"unused")
    monkeypatch.setenv("WORLDFORGE_DIT_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("WORLDFORGE_NUM_INFERENCE_STEPS", "8")
    monkeypatch.setenv("WORLDFORGE_REFINEMENT_SAMPLER", "consistency")
    get_settings.cache_clear()

    class MispairedRefiner:
        def __init__(self, **kwargs: object) -> None:
            pass

        def preload(self) -> None:
            raise RefinementPairingError("mis-paired refinement config")

    monkeypatch.setattr(main_module, "HoleRefiner", MispairedRefiner)

    with (
        pytest.raises(RefinementPairingError, match="mis-paired"),
        TestClient(main_module.app),
    ):
        pass
