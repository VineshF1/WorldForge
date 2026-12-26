import inspect
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reconstruction import depth as depth_mod
from reconstruction.depth import (
    DA3_MODEL_ID,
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


def _inverse_ramp(height: int = 48, width: int = 64) -> np.ndarray:
    """V2 HF pipeline convention: larger values are closer, not farther."""
    row = np.linspace(10.0, 0.0, width, dtype=np.float32)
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


def test_v2_small_is_fallback_and_da3_metric_large_is_go_candidate():
    # Week 3 Day 17 GO: production default is DA3METRIC-LARGE on CUDA (config);
    # reconstruction.depth keeps V2 Small as its fallback/CLI default.
    assert MODEL_ID == "depth-anything/Depth-Anything-V2-Small-hf"
    assert DA3_MODEL_ID == "depth-anything/DA3METRIC-LARGE"
    assert MODEL_LICENSE == "Apache-2.0"
    load_default = inspect.signature(depth_mod.load_model).parameters["model_id"].default
    run_default = inspect.signature(depth_mod.run).parameters["model_id"].default
    assert load_default == MODEL_ID
    assert run_default == MODEL_ID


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


def test_run_flips_v2_small_inverse_depth_to_larger_farther(tmp_path):
    scene_dir = tmp_path / "scene_v2_flip"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    raw = _inverse_ramp()
    model = FakeDepthModel({"predicted_depth": raw})

    result = run(scene_dir, model=model, model_id=MODEL_ID)

    saved = np.load(scene_dir / "depth.npy")
    assert result["depth_raw_min"] == pytest.approx(-10.0)
    assert result["depth_raw_max"] == pytest.approx(0.0)
    assert saved[0, 0] == pytest.approx(0.0)
    assert saved[0, -1] == pytest.approx(1.0)
    assert np.all(np.diff(saved[0]) > 0)


def test_run_keeps_da3_positive_depth_unflipped(tmp_path):
    scene_dir = tmp_path / "scene_da3_sign"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    model = FakeDepthModel({"predicted_depth": _ramp()})

    run(scene_dir, model=model, model_id=DA3_MODEL_ID)

    saved = np.load(scene_dir / "depth.npy")
    assert saved[0, 0] == pytest.approx(0.0)
    assert saved[0, -1] == pytest.approx(1.0)
    assert np.all(np.diff(saved[0]) > 0)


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


def test_round_process_res_rounds_up_to_multiple_of_14():
    assert depth_mod.round_process_res(504) == 504
    assert depth_mod.round_process_res(505) == 518
    assert depth_mod.round_process_res(1280) == 1288
    assert depth_mod.round_process_res(1288) == 1288
    with pytest.raises(ValueError):
        depth_mod.round_process_res(0)
    with pytest.raises(TypeError):
        depth_mod.round_process_res(True)


def test_process_res_ladder_steps_down_20_percent_to_504_floor():
    assert depth_mod._process_res_ladder(1288) == [1288, 1022, 812, 644, 504]


class FakeDa3InferenceModel:
    def __init__(self, fail_res: set[int] | None = None) -> None:
        self.fail_res = fail_res or set()
        self.process_res: list[int | None] = []

    def inference(self, images, **kwargs):
        res = kwargs.get("process_res")
        self.process_res.append(res)
        if res in self.fail_res:
            raise RuntimeError("CUDA out of memory")
        return types.SimpleNamespace(depth=np.ones((1, 4, 4), dtype=np.float32))


def test_da3_adapter_steps_down_on_cuda_oom():
    model = FakeDa3InferenceModel(fail_res={1288})
    adapter = depth_mod._Da3Adapter(model, target_long_side=1280, device="cuda")

    output = adapter(Image.new("RGB", (32, 24)))

    assert output["predicted_depth"].shape == (1, 4, 4)
    assert model.process_res == [1288, 1022]
    assert adapter.process_res == 1022


def test_da3_adapter_explicit_process_res_never_steps_down():
    model = FakeDa3InferenceModel(fail_res={1008})
    adapter = depth_mod._Da3Adapter(model, process_res=1008, device="cuda")

    with pytest.raises(RuntimeError, match="out of memory"):
        adapter(Image.new("RGB", (32, 24)))

    assert model.process_res == [1008]
    assert adapter.process_res == 1008


def test_da3_adapter_cpu_does_not_step_down_on_oom():
    model = FakeDa3InferenceModel(fail_res={1288})
    adapter = depth_mod._Da3Adapter(model, target_long_side=1280, device="cpu")

    with pytest.raises(RuntimeError, match="out of memory"):
        adapter(Image.new("RGB", (32, 24)))

    assert model.process_res == [1288]


def test_load_model_routes_da3_with_device_and_target(monkeypatch):
    seen: dict[str, object] = {}

    class FakeDa3Model:
        def to(self, device=None):
            seen["device"] = device
            return self

    class FakeDA3:
        @classmethod
        def from_pretrained(cls, model_id):
            seen["model_id"] = model_id
            return FakeDa3Model()

    fake_api = types.ModuleType("depth_anything_3.api")
    fake_api.DepthAnything3 = FakeDA3
    fake_pkg = types.ModuleType("depth_anything_3")
    fake_pkg.__path__ = []
    fake_pkg.api = fake_api
    monkeypatch.setitem(sys.modules, "depth_anything_3", fake_pkg)
    monkeypatch.setitem(sys.modules, "depth_anything_3.api", fake_api)

    model = depth_mod.load_model(
        DA3_MODEL_ID,
        device="cuda:1",
        target_long_side=1280,
    )

    assert seen == {"model_id": DA3_MODEL_ID, "device": "cuda:1"}
    assert isinstance(model, depth_mod._Da3Adapter)
    assert model.device == "cuda:1"
    assert model.target_long_side == 1280
    assert model.process_res == 1288


def test_load_da3_model_missing_package_has_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "depth_anything_3", None)
    monkeypatch.setitem(sys.modules, "depth_anything_3.api", None)

    with pytest.raises(RuntimeError, match="depth-anything-3"):
        depth_mod.load_da3_model(DA3_MODEL_ID, device="cuda")


def test_cli_target_long_side_reaches_load_model(tmp_path, monkeypatch, capsys):
    scene_dir = tmp_path / "scene_da3_cli"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    seen: dict[str, object] = {}

    def fake_load(model_id=MODEL_ID, device="cpu", **kwargs):
        seen["model_id"] = model_id
        seen["device"] = device
        seen["kwargs"] = kwargs
        return FakeDepthModel(_ramp())

    monkeypatch.setattr(depth_mod, "load_model", fake_load)

    assert (
        depth_mod.main(
            [
                "--scene-dir",
                str(scene_dir),
                "--model-id",
                DA3_MODEL_ID,
                "--device",
                "cuda",
                "--target-long-side",
                "1280",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert seen == {
        "model_id": DA3_MODEL_ID,
        "device": "cuda",
        "kwargs": {"target_long_side": 1280},
    }
    assert payload["depth_process_res"] == 1288
    assert payload["depth_target_long_side"] == 1280
