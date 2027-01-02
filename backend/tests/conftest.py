import numpy as np
import pytest
from PIL import Image

from backend.app import signaling
from backend.app.active_scene import clear_active_scene


class FakeDepthModel:
    """Deterministic depth stand-in for upload-pipeline tests (no torch)."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def __call__(self, image: Image.Image) -> object:
        assert isinstance(image, Image.Image)
        self.calls.append(image.size)
        width, height = image.size
        rows, columns = np.mgrid[0:height, 0:width]
        depth = (
            (columns / max(width - 1, 1)) * 0.6
            + (rows / max(height - 1, 1)) * 0.4
        ).astype(np.float32)
        return {"predicted_depth": depth}


@pytest.fixture()
def fake_depth_model(monkeypatch):
    import backend.app.scenes as scenes_module

    model = FakeDepthModel()
    monkeypatch.setattr(scenes_module, "_DEPTH_MODEL", None)
    monkeypatch.setattr(scenes_module, "_load_depth_model", lambda: model)
    return model


@pytest.fixture(autouse=True)
def _stub_upload_depth_model(fake_depth_model):
    """Keep upload tests offline: the real depth model is never downloaded."""
    return fake_depth_model


@pytest.fixture(autouse=True)
def _clear_active_scene():
    """The active scene is process-wide; keep tests independent."""
    clear_active_scene()
    yield
    clear_active_scene()
    signaling._scene_tracks.clear()
    signaling._observed_tracks.clear()
