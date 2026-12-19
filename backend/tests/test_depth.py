import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reconstruction import depth as depth_mod
from reconstruction.depth import (
    MODEL_ID,
    MODEL_LICENSE,
    find_source,
    normalize_depth,
    normals_from_depth,
    run,
)


def _photo(path: Path, size: tuple[int, int] = (64, 48)) -> Path:
    Image.new("RGB", size, (90, 120, 150)).save(path)
    return path


class FakeDepthModel:
    def __init__(self, output: object):
        self.output = output
        self.calls = 0

    def __call__(self, image: Image.Image) -> object:
        assert isinstance(image, Image.Image)
        self.calls += 1
        return self.output


def _ramp(height: int = 48, width: int = 64) -> np.ndarray:
    row = np.linspace(0.0, 10.0, width, dtype=np.float32)
    return np.tile(row, (height, 1))


def test_find_source_accepts_png_and_jpg(tmp_path):
    png_dir = tmp_path / "png"
    png_dir.mkdir()
    png = _photo(png_dir / "source.png")
    assert find_source(png_dir) == png

    jpg_dir = tmp_path / "jpg"
    jpg_dir.mkdir()
    jpg = _photo(jpg_dir / "source.jpg")
    assert find_source(jpg_dir) == jpg


def test_find_source_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_source(tmp_path)


def test_normalize_depth_scales_and_handles_flat_map():
    ramp = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    normalized = normalize_depth(ramp)
    assert normalized.min() == 0.0
    assert normalized.max() == 1.0
    assert np.allclose(normalized, [[0.0, 0.5, 1.0]])

    flat = normalize_depth(np.full((4, 4), 5.0, dtype=np.float32))
    assert np.all(flat == 0.0)


def test_normals_from_flat_depth_point_at_camera():
    normals = normals_from_depth(np.zeros((8, 8), dtype=np.float32))

    assert normals.shape == (8, 8, 3)
    assert np.allclose(normals[..., 0], 0.0)
    assert np.allclose(normals[..., 1], 0.0)
    assert np.allclose(normals[..., 2], 1.0)


def test_normals_from_depth_are_unit_length_and_tilt_with_gradient():
    normals = normals_from_depth(normalize_depth(_ramp()))

    lengths = np.linalg.norm(normals, axis=2)
    assert np.allclose(lengths, 1.0, atol=1e-5)
    assert not np.any(np.isnan(normals))
    assert np.all(normals[..., 0] < 0.0)
    assert np.all(normals[..., 2] > 0.0)


def test_run_writes_depth_and_normals_beside_photo(tmp_path):
    scene_dir = tmp_path / "scene123"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    model = FakeDepthModel({"predicted_depth": _ramp()})

    result = run(scene_dir, model=model)

    assert model.calls == 1
    assert result["scene_id"] == "scene123"
    assert result["model_id"] == MODEL_ID
    assert result["model_license"] == MODEL_LICENSE
    assert result["depth_shape"] == [48, 64]
    assert result["normals_shape"] == [48, 64, 3]
    assert result["depth_normalized_min"] == 0.0
    assert result["depth_normalized_max"] == 1.0
    assert result["normals_min"] >= -1.0
    assert result["normals_max"] <= 1.0
    assert result["elapsed_ms"] >= 0.0

    npy = np.load(scene_dir / "depth.npy")
    assert npy.dtype == np.float32
    assert npy.shape == (48, 64)
    assert npy.min() == 0.0 and npy.max() == 1.0

    with Image.open(scene_dir / "depth.png") as depth_png:
        assert depth_png.mode == "L"
        assert depth_png.size == (64, 48)
    with Image.open(scene_dir / "normals.png") as normals_png:
        assert normals_png.mode == "RGB"
        assert normals_png.size == (64, 48)

    assert sorted(p.name for p in scene_dir.iterdir()) == [
        "depth.npy",
        "depth.png",
        "normals.png",
        "source.png",
    ]


def test_run_accepts_the_pipeline_depth_image(tmp_path):
    scene_dir = tmp_path / "scene_pil"
    scene_dir.mkdir()
    _photo(scene_dir / "source.jpg")
    depth_image = Image.fromarray((_ramp() * 20).astype("uint8"))
    model = FakeDepthModel({"depth": depth_image})

    result = run(scene_dir, model=model)

    assert result["depth_shape"] == [48, 64]
    assert (scene_dir / "depth.png").is_file()


def test_run_without_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        run(tmp_path / "missing", model=FakeDepthModel(_ramp()))


def test_cli_prints_json_for_a_scene(tmp_path, monkeypatch, capsys):
    scene_dir = tmp_path / "scene_cli"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    monkeypatch.setattr(
        depth_mod,
        "load_model",
        lambda model_id=MODEL_ID, device="cpu": FakeDepthModel(_ramp()),
    )

    assert depth_mod.main(["--scene-dir", str(scene_dir)]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["scene_id"] == "scene_cli"
    assert payload["depth_shape"] == [48, 64]
    assert (scene_dir / "normals.png").is_file()


def test_pipeline_device_maps_cpu_cuda_and_indices():
    assert depth_mod.pipeline_device("cpu") == -1
    assert depth_mod.pipeline_device("cuda") == 0
    assert depth_mod.pipeline_device("cuda:1") == 1
    assert depth_mod.pipeline_device(2) == 2
    with pytest.raises(ValueError):
        depth_mod.pipeline_device("tpu")


def test_cli_device_flag_reaches_load_model(tmp_path, monkeypatch, capsys):
    scene_dir = tmp_path / "scene_gpu"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    seen: dict[str, object] = {}

    def fake_load(model_id=MODEL_ID, device="cpu"):
        seen["model_id"] = model_id
        seen["device"] = device
        return FakeDepthModel(_ramp())

    monkeypatch.setattr(depth_mod, "load_model", fake_load)

    assert (
        depth_mod.main(
            ["--scene-dir", str(scene_dir), "--model-id", "some/model", "--device", "cuda"]
        )
        == 0
    )
    capsys.readouterr()

    assert seen == {"model_id": "some/model", "device": "cuda"}
