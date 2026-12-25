"""Week 3 Day 16: candidate depth output compatibility checks.

No weights or network: synthetic maps cover Depth Anything 2 pipeline output
and Depth Anything 3 ``Prediction.depth`` conventions (``[N, H, W]`` float32,
relative or metric ranges, non-finite values) through depth_to_array,
normalize_depth, normals_from_depth, save_outputs and reconstruction.scene.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reconstruction.depth import (
    depth_to_array,
    normalize_depth,
    normals_from_depth,
    run,
    save_outputs,
)
from reconstruction.scene import build_scene


def _photo(path: Path, size: tuple[int, int] = (160, 120)) -> Path:
    Image.new("RGB", size, (90, 120, 150)).save(path)
    return path


def _plane(height: int, width: int, low: float, high: float) -> np.ndarray:
    row = np.linspace(low, high, width, dtype=np.float32)
    return np.tile(row, (height, 1)).astype(np.float32)


class FakeCandidate:
    def __init__(self, output: object) -> None:
        self.output = output
        self.calls = 0

    def __call__(self, image: Image.Image) -> object:
        assert isinstance(image, Image.Image)
        self.calls += 1
        return self.output


def test_da3_batched_output_squeezes_to_a_finite_relative_map():
    raw_map = _plane(36, 48, 0.4, 9.5)[None, :, :]  # Prediction.depth: [N, H, W]

    raw = depth_to_array({"predicted_depth": raw_map})
    normalized = normalize_depth(raw)
    normals = normals_from_depth(normalized)

    assert raw.shape == (36, 48)
    assert raw.dtype == np.float32
    assert raw.min() == pytest.approx(0.4)
    assert raw.max() == pytest.approx(9.5)
    assert normalized.shape == (36, 48)
    assert normalized.min() == 0.0
    assert normalized.max() == 1.0
    # Larger raw depth stays farther: min-max does not flip the convention.
    assert np.all(np.diff(normalized[0]) > 0)
    assert normals.shape == (36, 48, 3)
    assert np.all(np.isfinite(normals))
    lengths = np.linalg.norm(normals, axis=2)
    assert np.allclose(lengths, 1.0, atol=1e-5)
    assert np.all(normals[..., 0] < 0.0)
    assert np.all(normals[..., 2] > 0.0)


@pytest.mark.parametrize(
    ("model_id", "raw_range"),
    [
        ("depth-anything/DA3-SMALL", (0.6337374448776245, 1.1118345260620117)),
        ("depth-anything/DA3-BASE", (0.4568444788455963, 1.2560741901397705)),
        ("depth-anything/DA3MONO-LARGE", (0.4639917016029358, 1.5825499296188354)),
        ("depth-anything/DA3METRIC-LARGE", (1.6110188961029053, 2.667841911315918)),
    ],
)
def test_observed_4060_da3_shape_and_range_pass_depth_stage(
    tmp_path, model_id, raw_range
):
    # Shapes and raw ranges reported in docs/week3/EVALUATION.md (Day 16).
    scene_dir = tmp_path / "scene_4060"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    candidate = _plane(378, 504, *raw_range)[None, :, :]

    result = run(
        scene_dir,
        model=FakeCandidate({"predicted_depth": candidate}),
        model_id=model_id,
    )

    assert result["model_id"] == model_id
    assert result["depth_shape"] == [378, 504]
    assert result["depth_normalized_min"] == 0.0
    assert result["depth_normalized_max"] == 1.0
    saved = np.load(scene_dir / "depth.npy")
    assert saved.shape == (378, 504)
    assert saved.dtype == np.float32
    assert np.isfinite(saved).all()
    with Image.open(scene_dir / "normals.png") as normals_png:
        normals = np.asarray(normals_png, dtype=np.float32) / 255.0 * 2.0 - 1.0
    assert np.isfinite(normals).all()
    assert np.allclose(np.linalg.norm(normals, axis=2), 1.0, atol=0.02)
    assert normals.min() >= -1.0
    assert normals.max() <= 1.0


def test_relative_and_metric_ranges_reduce_to_the_same_relative_map():
    relative = _plane(24, 32, 0.05, 0.95)
    metric_meters = 0.55 + 5.25 * relative
    normalized = normalize_depth(relative)

    assert np.allclose(normalize_depth(metric_meters), normalized)

    # DA3METRIC-LARGE raw net output is multiplied by focal/300 for metres.
    # That scalar cancels under min-max, and the frozen contract stores only
    # a relative map (absolute metric scale is discarded).
    metric_net = _plane(24, 32, 0.24, 3.48)
    metric_scaled = 500.0 * metric_net / 300.0
    assert np.allclose(normalize_depth(metric_scaled), normalize_depth(metric_net))
    assert normalized.min() == 0.0
    assert normalized.max() == 1.0


def test_flat_relative_and_metric_maps_stay_finite():
    for value in (0.3, 2.5):
        flat = normalize_depth(np.full((6, 6), value, dtype=np.float32))
        normals = normals_from_depth(flat)

        assert np.all(flat == 0.0)
        assert np.all(normals[..., 0] == 0.0)
        assert np.all(normals[..., 1] == 0.0)
        assert np.all(normals[..., 2] == 1.0)
        assert np.isfinite(normals).all()


def test_unexpected_depth_conventions_are_rejected():
    assert depth_to_array({"predicted_depth": _plane(18, 24, 0.4, 9.0)}).shape == (
        18,
        24,
    )
    assert depth_to_array(
        {"predicted_depth": _plane(18, 24, 0.4, 9.0)[None, None, :, :]}
    ).shape == (18, 24)

    # Multi-image DA3 output is not a single-photo depth map.
    with pytest.raises(ValueError, match="2D depth map"):
        depth_to_array({"predicted_depth": np.stack([_plane(18, 24, 0, 1)] * 2)})
    # Channel-last arrays must not be silently reduced to one channel.
    with pytest.raises(ValueError, match="2D depth map"):
        depth_to_array({"predicted_depth": np.zeros((18, 24, 3), dtype=np.float32)})
    with pytest.raises(ValueError, match="no depth map"):
        depth_to_array({"predicted_depth": None})


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_depth_is_rejected_at_every_pipeline_stage(tmp_path, bad):
    raw = _plane(12, 16, 0.5, 2.0)
    raw[4, 5] = bad
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    finite = np.zeros((12, 16), dtype=np.float32)

    with pytest.raises(ValueError, match="non-finite"):
        depth_to_array({"predicted_depth": raw[None, :, :]})
    with pytest.raises(ValueError, match="non-finite"):
        normalize_depth(raw)
    with pytest.raises(ValueError, match="non-finite"):
        normals_from_depth(raw)
    with pytest.raises(ValueError, match="non-finite"):
        save_outputs(raw, finite, out_dir)
    with pytest.raises(ValueError, match="non-finite"):
        save_outputs(finite, raw, out_dir)
    assert list(out_dir.iterdir()) == []


def test_non_finite_candidate_output_writes_no_artifacts(tmp_path):
    scene_dir = tmp_path / "scene_bad_depth"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    raw = _plane(36, 48, 0.4, 9.0)[None, :, :]
    raw[0, 6, 7] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        run(
            scene_dir,
            model=FakeCandidate({"predicted_depth": raw}),
            model_id="depth-anything/DA3METRIC-LARGE",
        )

    assert sorted(path.name for path in scene_dir.iterdir()) == ["source.png"]


def test_scene_builder_rejects_non_finite_saved_depth(tmp_path):
    scene_dir = tmp_path / "scene_tampered"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    depth = _plane(36, 48, 0.4, 9.0)
    depth[3, 3] = np.inf
    np.save(scene_dir / "depth.npy", depth)

    with pytest.raises(ValueError, match="non-finite"):
        build_scene(scene_dir, grid_long_side=16, texture_long_side=32)

    assert not (scene_dir / "scene").exists()


def test_da3_candidate_saved_outputs_build_scene_without_model_internals(tmp_path):
    scene_dir = tmp_path / "scene_da3_metric"
    scene_dir.mkdir()
    source = _photo(scene_dir / "source.png")
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()

    # DA3-style [N, H, W] output at a different resolution than the photo,
    # carrying a metric-style range (metres).
    candidate = _plane(252, 336, 0.6, 9.4)[None, :, :]
    model = FakeCandidate({"predicted_depth": candidate})

    result = run(
        scene_dir,
        model=model,
        model_id="depth-anything/DA3METRIC-LARGE",
    )

    assert model.calls == 1
    assert result["model_id"] == "depth-anything/DA3METRIC-LARGE"
    assert result["depth_shape"] == [252, 336]
    assert result["normals_shape"] == [252, 336, 3]
    assert result["depth_normalized_min"] == 0.0
    assert result["depth_normalized_max"] == 1.0
    assert result["normals_min"] >= -1.0
    assert result["normals_max"] <= 1.0
    assert np.isfinite(result["normals_min"])
    assert np.isfinite(result["normals_max"])

    saved = np.load(scene_dir / "depth.npy")
    assert saved.dtype == np.float32
    assert saved.shape == (252, 336)
    assert saved.min() == 0.0
    assert saved.max() == 1.0
    assert np.isfinite(saved).all()

    with Image.open(scene_dir / "normals.png") as normals_png:
        assert normals_png.mode == "RGB"
        assert normals_png.size == (336, 252)
        normals = np.asarray(normals_png, dtype=np.float32) / 255.0 * 2.0 - 1.0
    assert np.isfinite(normals).all()
    assert np.allclose(np.linalg.norm(normals, axis=2), 1.0, atol=0.02)

    # Scene build reads only the saved photo and depth.npy; no candidate
    # model object or internals are needed.
    descriptor = build_scene(
        scene_dir, grid_long_side=16, texture_long_side=32, layers=3
    )

    assert descriptor["ready"] is True
    assert descriptor["representation"] == "layered_mesh"
    assert descriptor["scale"]["mode"] == "relative"
    assert descriptor["scale"]["near_m"] == 1.0
    assert descriptor["scale"]["far_m"] == 6.0
    assert descriptor["source"]["width"] == 160
    assert descriptor["source"]["height"] == 120
    assert descriptor["source"]["sha256"] == source_sha
    assert descriptor["camera"]["grid"] == [16, 12]
    assert descriptor["mesh"]["vertices"] == 16 * 12
    assert descriptor["mesh"]["triangles"] == 2 * 15 * 11
    assert (scene_dir / "scene" / "scene.gltf").is_file()
    assert (scene_dir / "scene" / "mesh.bin").is_file()
    assert (scene_dir / "scene" / "texture.png").is_file()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_sha
    assert sorted(path.name for path in scene_dir.iterdir()) == [
        "depth.npy",
        "depth.png",
        "normals.png",
        "scene",
        "source.png",
    ]
