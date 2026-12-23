import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reconstruction import benchmark_depth as bench_mod
from reconstruction.benchmark_depth import benchmark, short_name


def _photo(path: Path, size: tuple[int, int] = (64, 48)) -> Path:
    Image.new("RGB", size, (90, 120, 150)).save(path)
    return path


def _ramp(height: int = 48, width: int = 64, scale: float = 10.0) -> np.ndarray:
    row = np.linspace(0.0, scale, width, dtype=np.float32)
    return np.tile(row, (height, 1))


class FakeBenchModel:
    def __init__(self, scale: float):
        self.scale = scale
        self.calls = 0

    def __call__(self, image: Image.Image) -> object:
        assert isinstance(image, Image.Image)
        self.calls += 1
        return {"predicted_depth": _ramp(scale=self.scale)}


def test_short_name_strips_org_and_hf_suffix():
    assert short_name("depth-anything/Depth-Anything-V2-Small-hf") == (
        "depth-anything-v2-small"
    )
    assert short_name("depth-anything/Depth-Anything-V2-Large") == (
        "depth-anything-v2-large"
    )


class FakeCpuCuda:
    def is_available(self) -> bool:
        return False


class FakeCpuTorch:
    __version__ = "fake"

    def __init__(self) -> None:
        self.cuda = FakeCpuCuda()


def test_benchmark_reports_timings_and_saves_previews(tmp_path, monkeypatch):
    scene_dir = tmp_path / "scene_bench"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    monkeypatch.setattr(bench_mod, "_torch", lambda: FakeCpuTorch())
    calls: list[tuple[str, str]] = []
    models: dict[str, FakeBenchModel] = {}

    def loader(model_id: str, device: str = "cpu") -> FakeBenchModel:
        calls.append((model_id, device))
        model = FakeBenchModel(scale=10.0 if len(calls) == 1 else 40.0)
        models[model_id] = model
        return model

    result = benchmark(
        scene_dir,
        models=["org/Small-hf", "org/Large-hf"],
        device="cpu",
        runs=2,
        warmup=1,
        loader=loader,
    )

    assert calls == [("org/Small-hf", "cpu"), ("org/Large-hf", "cpu")]
    assert result["scene_id"] == "scene_bench"
    assert result["device"] == "cpu"
    assert result["cuda_available"] is False
    assert result["runs"] == 2
    entries = result["models"]
    assert [entry["model_id"] for entry in entries] == ["org/Small-hf", "org/Large-hf"]

    for entry in entries:
        assert len(entry["runs_ms"]) == 2
        assert entry["median_ms"] >= 0.0
        assert entry["mean_ms"] >= 0.0
        assert entry["load_ms"] >= 0.0
        assert entry["peak_allocated_mb"] is None
        assert entry["peak_reserved_mb"] is None
        assert entry["depth_shape"] == [48, 64]
        assert entry["raw_min"] == 0.0
        assert entry["raw_max"] > 0.0
        assert Path(entry["preview"]).is_file()

    assert entries[0]["raw_max"] == pytest.approx(10.0)
    assert entries[1]["raw_max"] == pytest.approx(40.0)
    assert models["org/Small-hf"].calls == 3
    assert models["org/Large-hf"].calls == 3

    assert sorted(path.name for path in (scene_dir / "bench").iterdir()) == [
        "large.png",
        "small.png",
    ]
    assert sorted(path.name for path in scene_dir.iterdir()) == ["bench", "source.png"]
    with Image.open(scene_dir / "bench" / "small.png") as preview:
        assert preview.mode == "L"
        assert preview.size == (64, 48)


def test_benchmark_records_failure_and_continues(tmp_path):
    scene_dir = tmp_path / "scene_fail"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")

    def loader(model_id: str, device: str = "cpu") -> FakeBenchModel:
        if model_id == "org/Bad-hf":
            raise RuntimeError("CUDA out of memory")
        return FakeBenchModel(scale=5.0)

    result = benchmark(
        scene_dir,
        models=["org/Bad-hf", "org/Good-hf"],
        device="cpu",
        runs=1,
        warmup=0,
        loader=loader,
    )

    bad, good = result["models"]
    assert bad == {
        "model_id": "org/Bad-hf",
        "device": "cpu",
        "error": "RuntimeError: CUDA out of memory",
    }
    assert good["model_id"] == "org/Good-hf"
    assert good["median_ms"] >= 0.0
    assert sorted(path.name for path in (scene_dir / "bench").iterdir()) == ["good.png"]


def test_benchmark_without_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        benchmark(tmp_path / "missing", loader=lambda model_id, device="cpu": None)


class FakeCuda:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def is_available(self) -> bool:
        return True

    def empty_cache(self) -> None:
        self.calls.append(("empty_cache",))

    def reset_peak_memory_stats(self, device=None) -> None:
        self.calls.append(("reset_peak_memory_stats", device))

    def synchronize(self, device=None) -> None:
        self.calls.append(("synchronize", device))

    def max_memory_allocated(self, device=None) -> int:
        self.calls.append(("max_memory_allocated", device))
        return 1024**2

    def max_memory_reserved(self, device=None) -> int:
        self.calls.append(("max_memory_reserved", device))
        return 2 * 1024**2


class FakeTorch:
    __version__ = "fake"

    def __init__(self) -> None:
        self.cuda = FakeCuda()

    def device(self, spec: str) -> tuple[str, str]:
        return ("cuda-device", spec)


def test_benchmark_cuda_memory_calls_target_selected_device(tmp_path, monkeypatch):
    scene_dir = tmp_path / "scene_cuda"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    fake = FakeTorch()
    monkeypatch.setattr(bench_mod, "_torch", lambda: fake)
    seen: dict[str, str] = {}

    def loader(model_id: str, device: str = "cpu") -> FakeBenchModel:
        seen["device"] = device
        return FakeBenchModel(scale=10.0)

    result = benchmark(
        scene_dir,
        models=["org/One-hf"],
        device="cuda:1",
        runs=1,
        warmup=0,
        loader=loader,
    )

    target = ("cuda-device", "cuda:1")
    assert seen["device"] == "cuda:1"
    assert result["cuda_available"] is True
    entry = result["models"][0]
    assert entry["device"] == "cuda:1"
    assert entry["peak_allocated_mb"] == 1.0
    assert entry["peak_reserved_mb"] == 2.0
    assert ("reset_peak_memory_stats", target) in fake.cuda.calls
    assert fake.cuda.calls.count(("synchronize", target)) == 2
    assert ("max_memory_allocated", target) in fake.cuda.calls
    assert ("max_memory_reserved", target) in fake.cuda.calls
    for call in fake.cuda.calls:
        if call[0] == "empty_cache":
            continue
        assert call[1] == target


def test_benchmark_cpu_device_skips_cuda_calls(tmp_path, monkeypatch):
    scene_dir = tmp_path / "scene_cpu_fake"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    fake = FakeTorch()
    monkeypatch.setattr(bench_mod, "_torch", lambda: fake)
    seen: dict[str, str] = {}

    def loader(model_id: str, device: str = "cpu") -> FakeBenchModel:
        seen["device"] = device
        return FakeBenchModel(scale=10.0)

    result = benchmark(
        scene_dir,
        models=["org/One-hf"],
        device="cpu",
        runs=1,
        warmup=0,
        loader=loader,
    )

    assert seen["device"] == "cpu"
    assert fake.cuda.calls == []
    assert result["models"][0]["peak_allocated_mb"] is None


def test_cli_prints_json_and_passes_models(tmp_path, monkeypatch, capsys):
    scene_dir = tmp_path / "scene_cli_bench"
    scene_dir.mkdir()
    _photo(scene_dir / "source.png")
    seen: dict[str, object] = {}

    def fake_load(model_id: str, device: str = "cpu") -> FakeBenchModel:
        seen["model_id"] = model_id
        seen["device"] = device
        return FakeBenchModel(scale=7.0)

    monkeypatch.setattr(bench_mod, "load_model", fake_load)

    assert (
        bench_mod.main(
            [
                "--scene-dir",
                str(scene_dir),
                "--models",
                "org/Only-Model-hf",
                "--device",
                "cpu",
                "--runs",
                "1",
                "--warmup",
                "0",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["scene_id"] == "scene_cli_bench"
    assert [entry["model_id"] for entry in payload["models"]] == ["org/Only-Model-hf"]
    assert seen == {"model_id": "org/Only-Model-hf", "device": "cpu"}
    assert (scene_dir / "bench" / "only-model.png").is_file()
