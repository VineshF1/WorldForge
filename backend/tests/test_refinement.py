"""Day 12 tests: hole masks, DiT refinement hook, blending, and fallbacks."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import types

import numpy as np
import pytest

import backend.app.refinement as refinement_module
from backend.app.actions import ActionQueue
from backend.app.hole_mask import hole_bbox, latent_hole_mask, pixel_hole_mask
from backend.app.refinement import (
    ACTION_INDICES,
    MODEL_UNAVAILABLE_LABEL,
    NO_HOLE_LABEL,
    PENDING_LABEL,
    REFINEMENT_FAILED_LABEL,
    HoleRefiner,
    ModelUnavailableError,
    frame_metadata_message,
)
from backend.app.render import (
    CameraPose,
    SceneGeometry,
    SceneVideoTrack,
    build_scene_track,
)
from backend.app.signaling import attach_frame_metadata

BACKGROUND = (12, 13, 14)


def _plane_geometry(n: int = 64, extent: float = 1.8, depth: float = -2.0) -> SceneGeometry:
    lin = np.linspace(-extent, extent, n, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    positions = np.stack(
        [xx.ravel(), yy.ravel(), np.full(n * n, depth, dtype=np.float32)], axis=1
    )
    colors = np.tile(np.array([220, 180, 140], dtype=np.uint8), (n * n, 1))
    return SceneGeometry(positions, colors, 60.0, grid=(n, n))


def _frame_with_right_hole(size: int = 64) -> np.ndarray:
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    ys, xs = np.mgrid[0:size, 0:size]
    observed = xs < size // 2
    frame[..., 0] = np.where(observed, 100 + xs, 12)
    frame[..., 1] = np.where(observed, 50 + ys, 13)
    frame[..., 2] = np.where(observed, 180, 14)
    return frame


def test_hole_mask_on_synthetic_geometry_after_turn():
    geometry = _plane_geometry()
    start_frame = geometry.render(CameraPose())
    start_pixel = pixel_hole_mask(start_frame)
    start_latent = geometry.hole_mask(CameraPose())

    assert start_pixel.shape == (512, 512)
    assert start_pixel.dtype == np.bool_
    assert start_latent.shape == (16, 16)
    assert start_latent.dtype == np.bool_
    assert start_pixel.mean() == 0.0
    assert not start_latent.any()

    pose = CameraPose()
    pose.apply("TURN_LEFT")
    turned_frame = geometry.render(pose)
    turned_pixel = pixel_hole_mask(turned_frame)
    turned_latent = geometry.hole_mask(pose)

    assert turned_pixel.mean() > 0.0
    assert turned_latent.any()
    assert np.array_equal(turned_latent, latent_hole_mask(turned_pixel))

    # Geometry behind the camera or at zero depth gives no reliable pixels.
    behind = SceneGeometry(
        np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        np.array([[250, 250, 250]], dtype=np.uint8),
        60.0,
    )
    no_depth = SceneGeometry(
        np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[250, 250, 250]], dtype=np.uint8),
        60.0,
    )
    for empty_geometry in (behind, no_depth):
        frame = empty_geometry.render(CameraPose())
        assert np.array_equal(frame, np.broadcast_to(
            np.array(BACKGROUND, dtype=np.uint8), (512, 512, 3)
        ))
        assert pixel_hole_mask(frame).all()
        assert empty_geometry.hole_mask(CameraPose()).all()


def test_latent_mask_max_pools_any_hole_pixel_to_its_cell():
    pixel = np.zeros((512, 512), dtype=bool)
    pixel[31, 31] = True
    latent = latent_hole_mask(pixel)
    assert latent.sum() == 1
    assert latent[0, 0]

    pixel = np.zeros((512, 512), dtype=bool)
    pixel[32, 32] = True
    assert latent_hole_mask(pixel)[1, 1]

    assert hole_bbox(np.zeros((4, 4), dtype=bool)) is None
    box = np.zeros((4, 4), dtype=bool)
    box[1:3, 2:4] = True
    assert hole_bbox(box) == [2, 1, 4, 3]


def test_invalid_hole_mask_and_inputs_rejected(tmp_path):
    with pytest.raises(TypeError):
        latent_hole_mask([[True] * 16 for _ in range(16)])
    with pytest.raises(TypeError):
        latent_hole_mask(np.zeros((16, 16), dtype=np.uint8))
    with pytest.raises(ValueError):
        latent_hole_mask(np.zeros((16, 32), dtype=bool))
    with pytest.raises(ValueError):
        latent_hole_mask(np.zeros((24, 24), dtype=bool))
    with pytest.raises(ValueError):
        latent_hole_mask(np.zeros((8, 8), dtype=bool))
    with pytest.raises(ValueError):
        latent_hole_mask(np.zeros((16, 16, 1), dtype=bool))
    with pytest.raises(ValueError):
        latent_hole_mask(np.zeros((0, 0), dtype=bool))
    with pytest.raises(ValueError):
        pixel_hole_mask(np.zeros((16, 16), dtype=np.uint8))
    with pytest.raises(ValueError):
        pixel_hole_mask(np.zeros((16, 16, 4), dtype=np.uint8))

    refiner = HoleRefiner(checkpoint_path=tmp_path / "missing.pt")
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        refiner.refine(frame, "TURN_LEFT", pixel_mask=np.zeros((16, 16), dtype=bool))
    with pytest.raises(TypeError):
        refiner.refine(frame, "TURN_LEFT", pixel_mask=np.zeros((32, 32), dtype=np.uint8))
    with pytest.raises(TypeError):
        refiner.refine(frame, "TURN_LEFT", pixel_mask=[[False] * 32] * 32)
    with pytest.raises(ValueError):
        refiner.refine(frame, "SPIN")
    with pytest.raises(TypeError):
        refiner.refine(frame.astype(np.float32), "NONE")


def test_history_noise_std_setting_is_validated_and_stored():
    assert HoleRefiner().history_noise_std == 0.0
    assert HoleRefiner().sampler == "auto"

    refiner = HoleRefiner(num_inference_steps=4, history_noise_std=0.05)

    assert refiner.num_inference_steps == 4
    assert refiner.history_noise_std == 0.05
    assert HoleRefiner(history_noise_std=1).history_noise_std == 1.0
    assert HoleRefiner(sampler="ddim").sampler == "ddim"
    assert HoleRefiner(sampler="consistency").sampler == "consistency"

    with pytest.raises(TypeError):
        HoleRefiner(history_noise_std=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        HoleRefiner(history_noise_std="0.1")  # type: ignore[arg-type]
    for bad in (-0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            HoleRefiner(history_noise_std=bad)
    for bad_sampler in ("", "euler", "DDIM", "auto "):
        with pytest.raises(ValueError, match="sampler"):
            HoleRefiner(sampler=bad_sampler)
    with pytest.raises(ValueError, match="sampler"):
        HoleRefiner(sampler=123)  # type: ignore[arg-type]


def test_env_step_override_reaches_executed_refinement_and_metadata(monkeypatch):
    torch = pytest.importorskip("torch")
    from backend.app.config import get_settings

    monkeypatch.setenv("WORLDFORGE_NUM_INFERENCE_STEPS", "3")
    monkeypatch.setenv("WORLDFORGE_HISTORY_NOISE_STD", "0.05")
    get_settings.cache_clear()
    try:
        settings = get_settings()
    finally:
        get_settings.cache_clear()

    calls: list[dict[str, object]] = []

    def fake_refine(model, context, action, hole_mask, **kwargs):
        calls.append(kwargs)
        return {
            "refined_latent": kwargs["observed_latent"].clone(),
            "elapsed_ms": 1.0,
        }

    def fake_decode(refined_latent, vae, *, hole_mask=None):
        return {"frame": torch.zeros(3, 128, 128)}

    api = {
        "torch": torch,
        "load_checkpoint": None,
        "decode_refined_frame": fake_decode,
        "refine_latents": fake_refine,
        "SDVAE": object,
    }
    monkeypatch.setattr(refinement_module, "_load_refinement_api", lambda: api)

    refiner = HoleRefiner(
        model=object(),
        vae=_FakeVAE(),
        num_inference_steps=settings.num_inference_steps,
        history_noise_std=settings.history_noise_std,
        seed=0,
    )
    result = refiner.refine(_frame_with_right_hole(), "TURN_LEFT")

    assert calls[0]["num_inference_steps"] == 3
    assert calls[0]["history_noise_std"] == 0.05
    assert calls[0]["sampler"] is None
    assert result.metadata["num_inference_steps"] == 3
    assert result.metadata["sampler"] == "ddim"
    assert refiner.history_noise_std == 0.05


def test_model_unavailable_falls_back_with_unfilled_region_marked(tmp_path):
    frame = _frame_with_right_hole()
    refiner = HoleRefiner(checkpoint_path=tmp_path / "missing.pt")

    result = refiner.refine(frame, "TURN_LEFT")

    assert np.array_equal(result.frame, frame)
    assert np.array_equal(result.pixel_hole_mask[:, 32:], np.ones((64, 32), dtype=bool))
    assert not result.pixel_hole_mask[:, :32].any()
    assert np.array_equal(result.generated_mask, result.pixel_hole_mask)
    generated = result.metadata["generated"]
    assert generated["filled"] is False
    assert generated["reason"] == "model_unavailable"
    assert generated["label"] == MODEL_UNAVAILABLE_LABEL
    assert "not filled" in generated["label"]
    assert "checkpoint not found" in generated["detail"]
    assert str(tmp_path / "missing.pt") in generated["detail"]
    assert generated["pixel_fraction"] == pytest.approx(0.5)
    assert generated["latent_fraction"] == pytest.approx(0.5)
    assert generated["latent_cells"] == 128
    assert generated["bbox"] == [32, 0, 64, 64]
    assert result.metadata["action_index"] == 3
    assert result.metadata["latent_grid"] == [16, 16]
    assert result.metadata["refine_ms"] is None


def test_model_unavailable_when_modules_missing(monkeypatch, tmp_path):
    frame = _frame_with_right_hole()
    checkpoint = tmp_path / "ignored.pt"
    checkpoint.write_bytes(b"ignored")

    def missing_api():
        raise ModuleNotFoundError("No module named 'models.dit.refine'")

    monkeypatch.setattr(refinement_module, "_load_refinement_api", missing_api)
    result = HoleRefiner(checkpoint_path=checkpoint).refine(
        frame, "TURN_RIGHT"
    )

    assert np.array_equal(result.frame, frame)
    assert result.metadata["generated"]["filled"] is False
    assert result.metadata["generated"]["reason"] == "model_unavailable"
    assert "modules are unavailable" in result.metadata["generated"]["detail"]
    assert result.metadata["action_index"] == 4


def test_mask_empty_skips_model_and_returns_observed_metadata(monkeypatch):
    def must_not_load():
        raise AssertionError("model must not load when the hole mask is empty")

    monkeypatch.setattr(refinement_module, "_load_refinement_api", must_not_load)
    frame = np.full((32, 32, 3), 90, dtype=np.uint8)
    refiner = HoleRefiner()

    result = refiner.refine(frame, "NONE")

    assert np.array_equal(result.frame, frame)
    assert result.latent_hole_mask.shape == (16, 16)
    assert not result.latent_hole_mask.any()
    assert not result.generated_mask.any()
    generated = result.metadata["generated"]
    assert generated["filled"] is False
    assert generated["reason"] == "mask_empty"
    assert generated["label"] == NO_HOLE_LABEL
    assert generated["pixel_fraction"] == 0.0
    assert generated["latent_fraction"] == 0.0
    assert generated["bbox"] is None
    assert generated["latent_cells"] == 0
    assert result.metadata["action_index"] == 0


def test_action_indices_match_frozen_contract():
    assert ACTION_INDICES == {
        "NONE": 0,
        "MOVE_FORWARD": 1,
        "MOVE_BACKWARD": 2,
        "TURN_LEFT": 3,
        "TURN_RIGHT": 4,
        "PICK_OBJECT": 5,
        "STOP": 6,
        "RESET": 7,
    }


def test_scene_track_emits_generated_region_metadata_for_turn(tmp_path):
    geometry = SceneGeometry(
        positions=np.array([[0.0, 0.0, -1.0]], dtype=np.float32),
        colors=np.array([[255, 255, 255]], dtype=np.uint8),
        vertical_fov_degrees=60.0,
    )
    queue = ActionQueue()
    track = SceneVideoTrack(
        geometry,
        queue,
        width=96,
        height=96,
        fps=1000,
        refiner=HoleRefiner(checkpoint_path=tmp_path / "missing.pt"),
    )
    messages: list[dict[str, object]] = []
    track.set_frame_callback(messages.append)

    asyncio.run(track.recv())

    assert len(messages) == 1
    first = messages[0]
    assert first["type"] == "frame"
    assert first["frame_index"] == 0
    assert first["action"] == "NONE"
    assert first["pixel_shape"] == [96, 96]
    assert first["latent_grid"] == [16, 16]
    generated = first["generated"]
    assert isinstance(generated, dict)
    assert generated["filled"] is False
    assert generated["reason"] == "model_unavailable"
    assert generated["label"] == MODEL_UNAVAILABLE_LABEL
    assert 0.0 < generated["pixel_fraction"] <= 1.0
    assert generated["bbox"] is not None
    assert track.last_refinement is not None
    assert track.last_metadata == first

    queue.submit("TURN_LEFT", 1)
    asyncio.run(track.recv())

    second = messages[-1]
    assert second["frame_index"] == 1
    assert second["action"] == "TURN_LEFT"
    assert second["action_index"] == 3
    assert second["generated"]["pixel_fraction"] > 0.99
    assert frame_metadata_message({"action": "TURN_LEFT"}, 4) == {
        "type": "frame",
        "frame_index": 4,
        "action": "TURN_LEFT",
    }

    track.set_frame_callback(None)
    asyncio.run(track.recv())
    assert len(messages) == 2


class _FakeChannel:
    def __init__(self) -> None:
        self.readyState = "open"
        self.sent: list[str] = []
        self.handlers: dict[str, object] = {}

    def send(self, data: str) -> None:
        self.sent.append(data)

    def on(self, event: str, handler=None):
        if handler is None:
            def decorator(func):
                self.handlers[event] = func
                return func

            return decorator
        self.handlers[event] = handler
        return handler


def test_frame_metadata_attaches_to_datachannel_and_clears_on_close(tmp_path):
    geometry = SceneGeometry(
        positions=np.array([[0.0, 0.0, -1.0]], dtype=np.float32),
        colors=np.array([[255, 255, 255]], dtype=np.uint8),
        vertical_fov_degrees=60.0,
    )
    track = SceneVideoTrack(
        geometry,
        ActionQueue(),
        width=64,
        height=64,
        fps=1000,
        refiner=HoleRefiner(checkpoint_path=tmp_path / "missing.pt"),
    )
    channel = _FakeChannel()
    attach_frame_metadata(track, channel)

    asyncio.run(track.recv())

    assert len(channel.sent) == 1
    payload = json.loads(channel.sent[0])
    assert payload["type"] == "frame"
    assert payload["frame_index"] == 0
    assert payload["generated"]["filled"] is False
    assert payload["generated"]["label"] == MODEL_UNAVAILABLE_LABEL

    assert "close" in channel.handlers
    channel.handlers["close"]()
    asyncio.run(track.recv())
    assert len(channel.sent) == 1


class _FakeVAE:
    """Torch VAE stand-in with SDVAE's encode/decode shapes."""

    def __init__(self) -> None:
        self.encode_calls = 0

    def encode(self, frames):
        import torch
        import torch.nn.functional as F

        self.encode_calls += 1
        pooled = F.adaptive_avg_pool2d(frames, (16, 16))
        return torch.cat([pooled[:, :3], pooled.mean(dim=1, keepdim=True)], dim=1)

    def decode(self, latents):
        import torch.nn.functional as F

        base = latents[:, :3]
        return F.interpolate(
            base, size=(128, 128), mode="bilinear", align_corners=False
        ).clamp(-1.0, 1.0)


def test_refined_hole_preserves_observed_pixels_and_labels_generated(monkeypatch):
    torch = pytest.importorskip("torch")
    from models.dit.model import ActionConditionedDiT, DiTConfig
    from models.dit.refine import GENERATED_REGION_LABEL

    torch.manual_seed(0)
    config = DiTConfig(
        hidden_dim=32,
        depth=1,
        num_heads=4,
        mlp_ratio=2.0,
        context_frames=4,
    )
    model = ActionConditionedDiT(config).eval()
    fake_vae = _FakeVAE()

    real_api = refinement_module._load_refinement_api()
    calls: list[dict[str, object]] = []

    def spy_api():
        def spy_refine(model_, context, action, hole_mask, **kwargs):
            calls.append(
                {
                    "action": action,
                    "mask_shape": tuple(hole_mask.shape),
                    "mask_dtype": hole_mask.dtype,
                    "context_shape": tuple(context.shape),
                    "observed_shape": tuple(kwargs["observed_latent"].shape),
                    "steps": kwargs["num_inference_steps"],
                    "seed": kwargs["seed"],
                    "renderer_action": kwargs["renderer_metadata"]["action"],
                }
            )
            return real_api["refine_latents"](
                model_, context, action, hole_mask, **kwargs
            )

        return {**real_api, "refine_latents": spy_refine}

    monkeypatch.setattr(refinement_module, "_load_refinement_api", spy_api)
    refiner = HoleRefiner(
        model=model, vae=fake_vae, num_inference_steps=2, seed=7
    )
    frame = _frame_with_right_hole()

    result = refiner.refine(frame, "TURN_LEFT")

    assert fake_vae.encode_calls == 1
    assert [call["action"] for call in calls] == [3]
    assert calls[0]["mask_shape"] == (16, 16)
    assert calls[0]["mask_dtype"] == torch.bool
    assert calls[0]["context_shape"] == (4, 4, 16, 16)
    assert calls[0]["observed_shape"] == (4, 16, 16)
    assert calls[0]["steps"] == 2
    assert calls[0]["seed"] == 7
    assert calls[0]["renderer_action"] == "TURN_LEFT"

    expected_hole = np.zeros((64, 64), dtype=bool)
    expected_hole[:, 32:] = True
    assert np.array_equal(result.pixel_hole_mask, expected_hole)
    assert np.array_equal(result.generated_mask, expected_hole)
    assert np.array_equal(result.latent_hole_mask, latent_hole_mask(expected_hole))
    assert np.array_equal(result.frame[~expected_hole], frame[~expected_hole])
    assert not np.array_equal(result.frame[expected_hole], frame[expected_hole])

    generated = result.metadata["generated"]
    assert generated["filled"] is True
    assert generated["reason"] == "refined"
    assert generated["label"] == GENERATED_REGION_LABEL
    assert generated["pixel_fraction"] == pytest.approx(0.5)
    assert generated["latent_fraction"] == pytest.approx(0.5)
    assert generated["latent_cells"] == 128
    assert generated["bbox"] == [32, 0, 64, 64]
    assert generated["detail"] is None
    assert result.metadata["action"] == "TURN_LEFT"
    assert result.metadata["action_index"] == 3
    assert result.metadata["refine_ms"] is not None
    assert result.metadata["refine_ms"] >= 0.0
    assert result.metadata["elapsed_ms"] >= result.metadata["refine_ms"]
    assert result.metadata["num_inference_steps"] == 2
    assert result.metadata["seed"] == 7

    right = refiner.refine(frame, "TURN_RIGHT")
    assert [call["action"] for call in calls] == [3, 4]
    assert right.metadata["action"] == "TURN_RIGHT"
    assert right.metadata["action_index"] == 4
    assert fake_vae.encode_calls == 2


def test_refiner_auto_sampler_follows_checkpoint_metadata(monkeypatch):
    torch = pytest.importorskip("torch")
    from models.dit.model import ActionConditionedDiT, DiTConfig
    from models.dit.refine import GENERATED_REGION_LABEL
    from models.dit.smoke import DEFAULT_NUM_TIMESTEPS

    torch.manual_seed(0)
    config = DiTConfig(
        hidden_dim=32,
        depth=1,
        num_heads=4,
        mlp_ratio=2.0,
        context_frames=4,
    )
    model = ActionConditionedDiT(config).eval()
    model.refinement_sampler = "consistency"
    model.consistency_sigma_data = 0.7
    recorded_timesteps: list[int] = []
    orig_forward = model.forward

    def _recording_forward(*args, **kwargs):
        recorded_timesteps.append(int(kwargs["timestep"][0].item()))
        return orig_forward(*args, **kwargs)

    model.forward = _recording_forward  # type: ignore[method-assign]
    real_api = refinement_module._load_refinement_api()
    calls: list[dict[str, object]] = []

    def spy_api():
        def spy_refine(model_, context, action, hole_mask, **kwargs):
            calls.append(kwargs)
            return real_api["refine_latents"](model_, context, action, hole_mask, **kwargs)

        return {**real_api, "refine_latents": spy_refine}

    monkeypatch.setattr(refinement_module, "_load_refinement_api", spy_api)
    fake_vae = _FakeVAE()
    refiner = HoleRefiner(
        model=model, vae=fake_vae, num_inference_steps=4, seed=3
    )
    frame = _frame_with_right_hole()

    result = refiner.refine(frame, "TURN_LEFT")

    assert calls[0]["sampler"] is None
    assert calls[0]["num_inference_steps"] == 4
    assert recorded_timesteps == torch.linspace(
        DEFAULT_NUM_TIMESTEPS - 1, 0, steps=4, dtype=torch.int64
    ).tolist()
    generated = result.metadata["generated"]
    assert generated["filled"] is True
    assert generated["label"] == GENERATED_REGION_LABEL
    assert result.metadata["sampler"] == "consistency"
    assert result.metadata["num_inference_steps"] == 4
    holes = result.pixel_hole_mask
    assert np.array_equal(result.frame[~holes], frame[~holes])
    assert not np.array_equal(result.frame[holes], frame[holes])

    # An explicit sampler overrides checkpoint metadata and drives the same loop.
    recorded_timesteps.clear()
    override = HoleRefiner(
        model=model, vae=_FakeVAE(), num_inference_steps=2, seed=3, sampler="ddim"
    )
    override_result = override.refine(frame, "TURN_RIGHT")
    assert calls[-1]["sampler"] == "ddim"
    assert recorded_timesteps == torch.linspace(
        DEFAULT_NUM_TIMESTEPS - 1, 0, steps=2, dtype=torch.int64
    ).tolist()
    assert override_result.metadata["sampler"] == "ddim"


def test_refiner_metadata_reports_configured_sampler_when_unfilled():
    frame = _frame_with_right_hole()
    assert (
        HoleRefiner(sampler="consistency")
        .failure_result(frame, "TURN_LEFT", "boom")
        .metadata["sampler"]
        == "consistency"
    )
    assert (
        HoleRefiner(sampler="ddim")
        .failure_result(frame, "TURN_LEFT", "boom")
        .metadata["sampler"]
        == "ddim"
    )
    # ``auto`` is unresolved until a model is loaded or injected; do not
    # fabricate the legacy DDIM default before then.
    assert (
        HoleRefiner()
        .failure_result(frame, "TURN_LEFT", "boom")
        .metadata["sampler"]
        is None
    )


def test_unloaded_auto_refiner_does_not_report_ddim_for_consistency_model(
    monkeypatch, tmp_path
):
    checkpoint = tmp_path / "consistency_student.pt"
    checkpoint.write_bytes(b"stub")
    model = types.SimpleNamespace(
        refinement_sampler="consistency",
        config=types.SimpleNamespace(latent_size=16),
    )
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})
    monkeypatch.setattr(
        refinement_module,
        "_load_refinement_api",
        lambda: {
            "torch": fake_torch,
            "load_checkpoint": lambda path, *, device="cpu": (model, {}),
            "decode_refined_frame": None,
            "refine_latents": None,
            "SDVAE": lambda *, device="cpu": object(),
        },
    )
    empty_frame = np.full((64, 64, 3), 90, dtype=np.uint8)
    refiner = HoleRefiner(
        checkpoint_path=checkpoint,
        num_inference_steps=4,
        sampler="auto",
    )

    before = refiner.quick_result(empty_frame, "TURN_LEFT")
    assert before.metadata["generated"]["reason"] == "mask_empty"
    assert before.metadata["sampler"] is None

    refiner.preload()
    after = refiner.quick_result(empty_frame, "TURN_LEFT")
    assert after.metadata["generated"]["reason"] == "mask_empty"
    assert after.metadata["sampler"] == "consistency"

    injected = HoleRefiner(
        model=model, vae=object(), num_inference_steps=4, sampler="auto"
    )
    assert (
        injected.quick_result(empty_frame, "TURN_LEFT").metadata["sampler"]
        == "consistency"
    )

    explicit = HoleRefiner(
        checkpoint_path=checkpoint,
        num_inference_steps=4,
        sampler="consistency",
    )
    assert (
        explicit.quick_result(empty_frame, "TURN_LEFT").metadata["sampler"]
        == "consistency"
    )


def test_mispaired_sampler_and_steps_are_rejected(monkeypatch):
    monkeypatch.setattr(
        refinement_module,
        "_load_refinement_api",
        lambda: {
            "torch": None,
            "load_checkpoint": None,
            "decode_refined_frame": None,
            "refine_latents": None,
            "SDVAE": None,
        },
    )
    vae = object()

    def model(sampler: str) -> object:
        return types.SimpleNamespace(
            refinement_sampler=sampler,
            config=types.SimpleNamespace(latent_size=16),
        )

    for sampler, steps, match in (
        ("consistency", 8, "consistency student requires num_inference_steps=4"),
        ("consistency", 3, "consistency student requires num_inference_steps=4"),
        ("ddim", 4, "legacy DDIM teacher cannot use num_inference_steps=4"),
    ):
        refiner = HoleRefiner(
            model=model(sampler), vae=vae, num_inference_steps=steps
        )
        with pytest.raises(ValueError, match=match):
            refiner.preload()

    HoleRefiner(
        model=model("consistency"), vae=vae, num_inference_steps=4
    ).preload()
    HoleRefiner(model=model("ddim"), vae=vae, num_inference_steps=8).preload()


def _write_renderable_scene(root):
    from PIL import Image

    from reconstruction.scene import build_scene

    scene_id = "c" * 32
    scene_dir = root / scene_id
    scene_dir.mkdir(parents=True)
    Image.new("RGB", (96, 72), (20, 40, 60)).save(scene_dir / "source.png")
    rows, columns = np.mgrid[0:72, 0:96]
    depth = ((columns / 95) * 0.6 + (rows / 71) * 0.4).astype(np.float32)
    np.save(scene_dir / "depth.npy", depth)
    build_scene(scene_dir, grid_long_side=16, texture_long_side=32, layers=3)
    return scene_id


def test_paired_env_config_build_scene_track_executes_four_step_consistency(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    from backend.app.config import get_settings
    from models.dit.model import ActionConditionedDiT, DiTConfig
    from models.dit.refine import GENERATED_REGION_LABEL
    from models.dit.smoke import DEFAULT_NUM_TIMESTEPS

    scene_id = _write_renderable_scene(tmp_path)
    checkpoint = tmp_path / "dit_hm3d_cd.pt"
    checkpoint.write_bytes(b"unused")
    monkeypatch.setenv("WORLDFORGE_DIT_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("WORLDFORGE_NUM_INFERENCE_STEPS", "4")
    monkeypatch.setenv("WORLDFORGE_HISTORY_NOISE_STD", "0.0")
    monkeypatch.setenv("WORLDFORGE_REFINEMENT_SAMPLER", "auto")
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})
    get_settings.cache_clear()

    torch.manual_seed(0)
    model = ActionConditionedDiT(
        DiTConfig(
            hidden_dim=32,
            depth=1,
            num_heads=4,
            mlp_ratio=2.0,
            context_frames=4,
        )
    ).eval()
    model.refinement_sampler = "consistency"
    model.consistency_sigma_data = 0.7
    recorded_timesteps: list[int] = []
    orig_forward = model.forward

    def _recording_forward(*args, **kwargs):
        recorded_timesteps.append(int(kwargs["timestep"][0].item()))
        return orig_forward(*args, **kwargs)

    model.forward = _recording_forward  # type: ignore[method-assign]

    real_api = refinement_module._load_refinement_api()
    calls: list[dict[str, object]] = []
    fake_vae = _FakeVAE()

    def spy_refine(model_, context, action, hole_mask, **kwargs):
        calls.append(kwargs)
        return real_api["refine_latents"](model_, context, action, hole_mask, **kwargs)

    monkeypatch.setattr(
        refinement_module,
        "_load_refinement_api",
        lambda: {
            "torch": torch,
            "load_checkpoint": lambda path, *, device="cpu": (
                model,
                {"sampler": "consistency"},
            ),
            "decode_refined_frame": real_api["decode_refined_frame"],
            "refine_latents": spy_refine,
            "SDVAE": lambda *, device="cpu": fake_vae,
        },
    )

    track = None
    try:
        track = build_scene_track(scene_id, tmp_path, ActionQueue())
        assert track is not None
        refiner = track._refiner
        assert refiner.checkpoint_path == checkpoint
        assert refiner.num_inference_steps == 4
        assert refiner.history_noise_std == 0.0
        assert refiner.sampler == "auto"

        frame = _frame_with_right_hole()
        result = refiner.refine(frame, "TURN_LEFT")
    finally:
        if track is not None:
            track.stop()
        get_settings.cache_clear()

    assert calls[0]["num_inference_steps"] == 4
    assert calls[0]["history_noise_std"] == 0.0
    assert calls[0]["sampler"] is None
    assert recorded_timesteps == torch.linspace(
        DEFAULT_NUM_TIMESTEPS - 1, 0, steps=4, dtype=torch.int64
    ).tolist()
    assert result.metadata["num_inference_steps"] == 4
    assert result.metadata["sampler"] == "consistency"
    generated = result.metadata["generated"]
    assert generated["filled"] is True
    assert generated["label"] == GENERATED_REGION_LABEL
    holes = result.pixel_hole_mask
    assert np.array_equal(result.frame[~holes], frame[~holes])
    assert not np.array_equal(result.frame[holes], frame[holes])


def test_latent_mask_matches_pavan_refinement_contract():
    torch = pytest.importorskip("torch")
    from models.dit.refine import (
        downsample_hole_mask,
        hole_mask_from_render_frame,
    )

    geometry = _plane_geometry()
    pose = CameraPose()
    pose.apply("TURN_LEFT")
    frame = geometry.render(pose)
    pixel_mask = pixel_hole_mask(frame)
    ours = latent_hole_mask(pixel_mask)

    from_frame = hole_mask_from_render_frame(frame)
    assert from_frame.dtype == torch.bool
    assert tuple(from_frame.shape) == (16, 16)
    assert np.array_equal(ours, from_frame.numpy())

    direct = downsample_hole_mask(torch.from_numpy(pixel_mask), latent_size=16)
    assert np.array_equal(ours, direct.squeeze(0).squeeze(0).numpy())

    tiny = np.zeros((512, 512), dtype=bool)
    tiny[500, 20] = True
    assert np.array_equal(
        latent_hole_mask(tiny),
        downsample_hole_mask(torch.from_numpy(tiny), latent_size=16)
        .squeeze(0)
        .squeeze(0)
        .numpy(),
    )


def test_preload_loads_engine_once_and_reuses_cache(monkeypatch, tmp_path):
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_bytes(b"fake")
    load_calls: list[tuple[object, str]] = []
    vae_calls: list[str] = []

    class _FakeModel:
        class config:
            latent_size = 16

    class _FakeVAE:
        def __init__(self, *, device: str = "cpu") -> None:
            vae_calls.append(device)

    def load_checkpoint(path, *, device="cpu"):
        load_calls.append((path, device))
        return _FakeModel(), {}

    def fake_api():
        return {
            "torch": None,
            "load_checkpoint": load_checkpoint,
            "decode_refined_frame": None,
            "refine_latents": None,
            "SDVAE": _FakeVAE,
        }

    monkeypatch.setattr(refinement_module, "_load_refinement_api", fake_api)
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})

    first = HoleRefiner(checkpoint_path=checkpoint)
    second = HoleRefiner(checkpoint_path=checkpoint)
    first.preload()
    second.preload()

    assert len(load_calls) == 1
    assert load_calls[0] == (checkpoint, "cpu")
    assert vae_calls == ["cpu"]
    assert first.resolved_device == "cpu"
    assert second.resolved_device == "cpu"


def test_auto_device_selects_cuda_when_available(monkeypatch, tmp_path):
    checkpoint = tmp_path / "fake-cuda.pt"
    checkpoint.write_bytes(b"fake")
    load_calls: list[str] = []
    vae_calls: list[str] = []

    class _FakeModel:
        class config:
            latent_size = 16

    class _FakeVAE:
        def __init__(self, *, device: str = "cpu") -> None:
            vae_calls.append(device)

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

    class _FakeTorch:
        cuda = _FakeCuda()

    def load_checkpoint(path, *, device="cpu"):
        load_calls.append(device)
        return _FakeModel(), {}

    def fake_api():
        return {
            "torch": _FakeTorch(),
            "load_checkpoint": load_checkpoint,
            "decode_refined_frame": None,
            "refine_latents": None,
            "SDVAE": _FakeVAE,
        }

    monkeypatch.setattr(refinement_module, "_load_refinement_api", fake_api)
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})

    refiner = HoleRefiner(checkpoint_path=checkpoint)
    refiner.preload()

    assert refiner.resolved_device == "cuda"
    assert load_calls == ["cuda"]
    assert vae_calls == ["cuda"]

    # Explicit cpu still wins on a CUDA machine.
    cpu_refiner = HoleRefiner(checkpoint_path=checkpoint, device="cpu")
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})
    cpu_refiner.preload()
    assert cpu_refiner.resolved_device == "cpu"
    assert load_calls == ["cuda", "cpu"]
    assert vae_calls == ["cuda", "cpu"]


def test_auto_device_falls_back_to_cpu_when_cuda_probe_fails(monkeypatch, tmp_path):
    checkpoint = tmp_path / "fake-broken-cuda.pt"
    checkpoint.write_bytes(b"fake")
    load_calls: list[str] = []

    class _FakeModel:
        class config:
            latent_size = 16

    class _FakeVAE:
        def __init__(self, *, device: str = "cpu") -> None:
            self.device = device

    class _BrokenCuda:
        @staticmethod
        def is_available() -> bool:
            raise RuntimeError("driver probe failed")

    class _FakeTorch:
        cuda = _BrokenCuda()

    def load_checkpoint(path, *, device="cpu"):
        load_calls.append(device)
        return _FakeModel(), {}

    monkeypatch.setattr(
        refinement_module,
        "_load_refinement_api",
        lambda: {
            "torch": _FakeTorch(),
            "load_checkpoint": load_checkpoint,
            "decode_refined_frame": None,
            "refine_latents": None,
            "SDVAE": _FakeVAE,
        },
    )
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})

    refiner = HoleRefiner(checkpoint_path=checkpoint)
    refiner.preload()

    assert refiner.resolved_device == "cpu"
    assert load_calls == ["cpu"]

    with pytest.raises(ValueError):
        HoleRefiner(device="")
    with pytest.raises(ValueError):
        HoleRefiner(device=123)  # type: ignore[arg-type]


def test_preload_missing_checkpoint_raises_unavailable(tmp_path):
    missing = tmp_path / "missing.pt"
    refiner = HoleRefiner(checkpoint_path=missing)

    with pytest.raises(ModelUnavailableError, match="checkpoint not found"):
        refiner.preload()

    frame = _frame_with_right_hole()
    result = refiner.refine(frame, "TURN_LEFT")
    assert result.metadata["generated"]["reason"] == "model_unavailable"
    assert str(missing) in result.metadata["generated"]["detail"]
    assert np.array_equal(result.frame, frame)


def test_failure_result_marks_unfilled_region_without_faking_a_fill():
    frame = _frame_with_right_hole()
    refiner = HoleRefiner()
    result = refiner.failure_result(frame, "TURN_RIGHT", "boom")

    assert np.array_equal(result.frame, frame)
    assert np.array_equal(result.generated_mask, result.pixel_hole_mask)
    generated = result.metadata["generated"]
    assert generated["filled"] is False
    assert generated["reason"] == "refinement_failed"
    assert generated["label"] == REFINEMENT_FAILED_LABEL
    assert generated["detail"] == "boom"
    assert generated["bbox"] == [32, 0, 64, 64]
    assert result.metadata["action_index"] == 4


class _GatedFakeVAE(_FakeVAE):
    """Fake VAE that blocks inside decode until released."""

    def __init__(self, release: threading.Event) -> None:
        super().__init__()
        self.release = release
        self.decode_started = threading.Event()

    def decode(self, latents):
        self.decode_started.set()
        assert self.release.wait(timeout=15)
        return super().decode(latents)


def test_scene_track_refines_in_background_and_swaps_refined_frame():
    torch = pytest.importorskip("torch")
    from models.dit.model import ActionConditionedDiT, DiTConfig
    from models.dit.refine import GENERATED_REGION_LABEL

    torch.manual_seed(0)
    config = DiTConfig(
        hidden_dim=32,
        depth=1,
        num_heads=4,
        mlp_ratio=2.0,
        context_frames=4,
    )
    model = ActionConditionedDiT(config).eval()
    release = threading.Event()
    fake_vae = _GatedFakeVAE(release)
    refiner = HoleRefiner(
        model=model, vae=fake_vae, num_inference_steps=1, seed=0
    )
    xs = np.linspace(-0.8, 0.0, 16, dtype=np.float32)
    ys = np.linspace(-0.6, 0.6, 16, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    geometry = SceneGeometry(
        positions=np.stack(
            [xx.ravel(), yy.ravel(), np.full(xx.size, -1.5, dtype=np.float32)],
            axis=1,
        ),
        colors=np.tile(np.array([200, 150, 100], dtype=np.uint8), (xx.size, 1)),
        vertical_fov_degrees=60.0,
        grid=(16, 16),
    )
    track = SceneVideoTrack(
        geometry, ActionQueue(), width=64, height=64, fps=1000, refiner=refiner
    )
    messages: list[dict[str, object]] = []
    track.set_frame_callback(messages.append)
    rendered = geometry.render(CameraPose(), 64, 64)

    started = time.perf_counter()
    asyncio.run(track.recv())
    first_elapsed = time.perf_counter() - started

    assert first_elapsed < 5.0
    assert len(messages) == 1
    assert messages[0]["generated"]["reason"] == "refining"
    assert messages[0]["generated"]["filled"] is False
    assert messages[0]["generated"]["label"] == PENDING_LABEL
    assert track.last_refinement is not None
    assert np.array_equal(track.last_refinement.frame, rendered)
    assert fake_vae.decode_started.wait(timeout=15)

    release.set()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        asyncio.run(track.recv())
        if track.last_metadata["generated"]["reason"] == "refined":
            break
        time.sleep(0.02)

    assert track.last_metadata["generated"]["reason"] == "refined"
    result = track.last_refinement
    assert result is not None
    holes = result.pixel_hole_mask
    assert holes.any()
    assert (~holes).any()
    assert np.array_equal(result.frame[~holes], rendered[~holes])
    assert not np.array_equal(result.frame[holes], rendered[holes])
    assert np.array_equal(result.generated_mask, holes)
    assert result.metadata["generated"]["filled"] is True
    assert result.metadata["generated"]["label"] == GENERATED_REGION_LABEL
    assert result.metadata["action"] == "NONE"
    assert messages[-1]["generated"]["reason"] == "refined"
    assert fake_vae.encode_calls == 1


def test_scene_track_worker_failure_falls_back_once(tmp_path):
    checkpoint = tmp_path / "unused.pt"
    checkpoint.write_bytes(b"unused")

    class _BrokenRefiner(HoleRefiner):
        attempts = 0

        def refine(self, rendered_rgb, action, *, pixel_mask=None):
            type(self).attempts += 1
            raise RuntimeError("boom")

    geometry = SceneGeometry(
        positions=np.array([[0.0, 0.0, -1.0]], dtype=np.float32),
        colors=np.array([[255, 255, 255]], dtype=np.uint8),
        vertical_fov_degrees=60.0,
    )
    track = SceneVideoTrack(
        geometry,
        ActionQueue(),
        width=64,
        height=64,
        fps=1000,
        refiner=_BrokenRefiner(checkpoint_path=checkpoint),
    )
    messages: list[dict[str, object]] = []
    track.set_frame_callback(messages.append)
    rendered = geometry.render(CameraPose(), 64, 64)

    asyncio.run(track.recv())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if track.last_metadata["generated"]["reason"] == "refinement_failed":
            break
        asyncio.run(track.recv())
        time.sleep(0.01)

    assert track.last_metadata["generated"]["reason"] == "refinement_failed"
    result = track.last_refinement
    assert result is not None
    assert np.array_equal(result.frame, rendered)
    assert np.array_equal(result.generated_mask, result.pixel_hole_mask)
    assert result.pixel_hole_mask.any()
    generated = result.metadata["generated"]
    assert generated["filled"] is False
    assert generated["label"] == REFINEMENT_FAILED_LABEL
    assert "boom" in generated["detail"]

    asyncio.run(track.recv())
    asyncio.run(track.recv())
    assert _BrokenRefiner.attempts == 1
    assert track.last_metadata["generated"]["reason"] == "refinement_failed"


def _tiny_refiner(seed: int = 0):
    """Build a tiny, CPU-working DiT + fake VAE + HoleRefiner for refinement tests."""
    torch = pytest.importorskip("torch")
    from models.dit.model import ActionConditionedDiT, DiTConfig

    torch.manual_seed(0)
    config = DiTConfig(
        hidden_dim=32,
        depth=1,
        num_heads=4,
        mlp_ratio=2.0,
        context_frames=4,
    )
    model = ActionConditionedDiT(config).eval()
    vae = _FakeVAE()
    return model, vae, HoleRefiner(model=model, vae=vae, num_inference_steps=1, seed=seed)


def test_refinement_context_is_current_observed_latent_not_generated_history(monkeypatch):
    """The DiT context is built from the current observed renderer latent only.

    It is the current encoded frame repeated across the context window; it is
    not a rolling latent-history window and contains no previously generated
    hole pixels.
    """
    torch = pytest.importorskip("torch")
    from models.dit.refine import GENERATED_REGION_LABEL

    _, _, refiner = _tiny_refiner()
    real_api = refinement_module._load_refinement_api()
    captured: dict[str, object] = {}

    def spy_api():
        def spy_refine(model_, context, action, hole_mask, **kwargs):
            captured["context"] = context.detach().clone()
            captured["observed_latent"] = kwargs["observed_latent"].detach().clone()
            return real_api["refine_latents"](
                model_, context, action, hole_mask, **kwargs
            )

        return {**real_api, "refine_latents": spy_refine}

    monkeypatch.setattr(refinement_module, "_load_refinement_api", spy_api)
    frame = _frame_with_right_hole()
    result = refiner.refine(frame, "TURN_LEFT")

    context = captured["context"]
    observed = captured["observed_latent"]
    assert tuple(context.shape) == (4, 4, 16, 16)
    assert tuple(observed.shape) == (4, 16, 16)
    for i in range(4):
        assert torch.equal(context[i], observed)
    assert result.metadata["generated"]["filled"] is True
    assert result.metadata["generated"]["reason"] == "refined"
    assert result.metadata["generated"]["label"] == GENERATED_REGION_LABEL
    assert result.metadata["num_inference_steps"] == 1
    # Observed pixels stay verbatim; only the hole takes DiT output.
    holes = result.pixel_hole_mask
    assert holes.any()
    assert np.array_equal(result.frame[~holes], frame[~holes])
    assert not np.array_equal(result.frame[holes], frame[holes])


def test_refiner_receives_context_through_renderer_path(monkeypatch):
    """Cross-module: SceneVideoTrack feeds HoleRefiner a context built from the
    current observed renderer frame, never from previously generated pixels."""
    torch = pytest.importorskip("torch")
    from models.dit.refine import GENERATED_REGION_LABEL

    _, _, refiner = _tiny_refiner()
    real_api = refinement_module._load_refinement_api()
    captured: dict[str, list[object]] = {"contexts": [], "observed": []}

    def spy_api():
        def spy_refine(model_, context, action, hole_mask, **kwargs):
            captured["contexts"].append(context.detach().clone())
            captured["observed"].append(kwargs["observed_latent"].detach().clone())
            return real_api["refine_latents"](
                model_, context, action, hole_mask, **kwargs
            )

        return {**real_api, "refine_latents": spy_refine}

    monkeypatch.setattr(refinement_module, "_load_refinement_api", spy_api)
    geometry = _plane_geometry()
    queue = ActionQueue()
    track = SceneVideoTrack(
        geometry, queue, width=64, height=64, fps=1000, refiner=refiner
    )
    messages: list[dict[str, object]] = []
    track.set_frame_callback(messages.append)

    asyncio.run(track.recv())
    queue.submit("TURN_LEFT", 1)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        asyncio.run(track.recv())
        if (
            track.last_metadata is not None
            and track.last_metadata["generated"]["reason"] == "refined"
        ):
            break
        time.sleep(0.01)

    assert track.last_metadata is not None
    assert track.last_metadata["generated"]["reason"] == "refined"
    assert track.last_metadata["generated"]["label"] == GENERATED_REGION_LABEL
    assert captured["contexts"], "refiner was not invoked through the renderer path"
    for ctx, obs in zip(captured["contexts"], captured["observed"]):
        assert tuple(ctx.shape) == (4, 4, 16, 16)
        for i in range(4):
            assert torch.equal(ctx[i], obs)
    track.stop()


def test_generated_fill_never_mutates_geometry_or_becomes_future_source(monkeypatch):
    """Generated hole fill is output-only: SceneGeometry (the source of future
    camera frames) is never mutated and never contains generated pixels."""
    _model, _, refiner = _tiny_refiner()
    geometry = _plane_geometry()
    pose = CameraPose()
    pose.apply("TURN_LEFT")
    raw = geometry.render(pose, 64, 64)
    raw_before = raw.copy()

    result = refiner.refine(raw, "TURN_LEFT")
    assert result.metadata["generated"]["filled"] is True
    holes = result.pixel_hole_mask
    assert holes.any()
    # The composited output differs from raw only in the hole (generated pixels).
    assert np.array_equal(result.frame[~holes], raw_before[~holes])
    assert not np.array_equal(result.frame[holes], raw_before[holes])

    # Re-rendering the same pose from geometry gives the original raw frame:
    # generated fill never becomes the source of future camera frames.
    raw_again = geometry.render(pose, 64, 64)
    assert np.array_equal(raw_again, raw_before)


def test_reset_clears_refinement_history_so_stale_context_is_not_reused(monkeypatch):
    """RESET clears cached refinement results so pre-RESET context is not reused."""
    _, _, refiner = _tiny_refiner()
    geometry = _plane_geometry()
    queue = ActionQueue()
    track = SceneVideoTrack(
        geometry, queue, width=64, height=64, fps=1000, refiner=refiner
    )
    track.set_frame_callback(lambda _m: None)

    asyncio.run(track.recv())
    queue.submit("TURN_LEFT", 1)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        asyncio.run(track.recv())
        if track.last_metadata is not None and track.last_metadata["generated"]["reason"] == "refined":
            break
        time.sleep(0.01)

    assert track.last_metadata is not None
    assert track.last_metadata["generated"]["reason"] == "refined"
    pre_reset_keys = set(track._completed_results.keys())
    assert len(pre_reset_keys) >= 1, "refinement state should be cached before RESET"

    queue.submit("RESET", 2)
    asyncio.run(track.recv())
    post_reset_keys = set(track._completed_results.keys())
    assert not pre_reset_keys & post_reset_keys, "stale pre-RESET context was reused"
    assert track.camera_pose.position == pytest.approx((0.0, 0.0, 0.0))
    assert track.camera_pose.yaw_degrees == pytest.approx(0.0)
    track.stop()


def test_new_scene_clears_refinement_state(monkeypatch):
    """A new scene gives a fresh track with no inherited refinement state."""
    _, _, refiner_a = _tiny_refiner()
    geometry_a = _plane_geometry()
    queue_a = ActionQueue()
    track_a = SceneVideoTrack(
        geometry_a, queue_a, width=64, height=64, fps=1000, refiner=refiner_a
    )
    track_a.set_frame_callback(lambda _m: None)

    asyncio.run(track_a.recv())
    queue_a.submit("TURN_LEFT", 1)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        asyncio.run(track_a.recv())
        if track_a.last_metadata is not None and track_a.last_metadata["generated"]["reason"] == "refined":
            break
        time.sleep(0.01)

    assert track_a.last_metadata is not None
    assert track_a.last_metadata["generated"]["reason"] == "refined"
    assert len(track_a._completed_results) >= 1

    # New scene: new track/refiner, empty refinement state, no leakage from scene A.
    geometry_b = SceneGeometry(
        positions=np.array([[0.0, 0.0, -1.0]], dtype=np.float32),
        colors=np.array([[255, 255, 255]], dtype=np.uint8),
        vertical_fov_degrees=60.0,
    )
    _, _, refiner_b = _tiny_refiner()
    track_b = SceneVideoTrack(
        geometry_b, ActionQueue(), width=64, height=64, fps=1000, refiner=refiner_b
    )
    assert track_b._completed_results == {}
    assert track_b._refiner is not track_a._refiner
    track_a.stop()
    track_b.stop()


def test_headless_adapter_seam_enforces_pairing_and_observed_only():
    """Verify the backend HoleRefiner <-> models.dit.headless seam."""
    pytest.importorskip("torch")
    from models.dit.headless import OBSERVED_ONLY_LABEL, HeadlessRefinementAdapter
    from models.dit.model import ActionConditionedDiT, DiTConfig

    model = ActionConditionedDiT(
        DiTConfig(hidden_dim=32, depth=1, num_heads=4, mlp_ratio=2.0, context_frames=4)
    ).eval()
    model.refinement_sampler = "consistency"
    model.consistency_sigma_data = 0.7
    fake_vae = _FakeVAE()
    frame = _frame_with_right_hole()

    # Paired consistency student runs cleanly through HoleRefiner.
    paired = HeadlessRefinementAdapter(
        model=model,
        vae=fake_vae,
        num_inference_steps=4,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
    )
    res = paired.refine(frame, "TURN_LEFT")
    assert res.metadata["sampler"] == "consistency"
    assert res.metadata["num_inference_steps"] == 4
    assert res.metadata["generated"]["filled"] is True
    assert np.array_equal(res.frame[~res.pixel_hole_mask], frame[~res.pixel_hole_mask])

    # Mis-paired student+8 raises RefinementPairingError through HoleRefiner.
    mispaired = HeadlessRefinementAdapter(
        model=model,
        vae=fake_vae,
        num_inference_steps=8,
        sampler="auto",
        seed=42,
    )
    with pytest.raises(refinement_module.RefinementPairingError, match="num_inference_steps=4"):
        mispaired.preload()

    # Observed-only never loads/calls HoleRefiner or DiT.
    obs_only = HeadlessRefinementAdapter(refine=False, seed=42)
    obs_res = obs_only.refine(frame, "TURN_LEFT")
    assert np.array_equal(obs_res.frame, frame)
    assert not obs_res.generated_mask.any()
    assert obs_res.metadata["generated"]["label"] == OBSERVED_ONLY_LABEL
    assert obs_res.metadata["generated"]["reason"] == "observed_only"


def test_scene_track_30fps_coalesces_newer_poses_without_blocking():
    """Verify 30 FPS geometry cadence stays non-blocking and never applies stale poses."""
    _, _, base_refiner = _tiny_refiner()
    first_started = threading.Event()
    first_release = threading.Event()
    calls: list[str] = []
    orig_refine = base_refiner.refine

    def gated_refine(rendered_rgb, action, *, pixel_mask=None):
        calls.append(action)
        if len(calls) == 1:
            first_started.set()
            assert first_release.wait(timeout=15.0)
        return orig_refine(rendered_rgb, action, pixel_mask=pixel_mask)

    base_refiner.refine = gated_refine  # type: ignore[method-assign]
    geometry = _plane_geometry()
    queue = ActionQueue()
    track = SceneVideoTrack(
        geometry, queue, width=64, height=64, fps=30, refiner=base_refiner
    )

    try:
        queue.submit("TURN_LEFT", 1)
        t0 = time.perf_counter()
        asyncio.run(track.recv())
        assert time.perf_counter() - t0 < 1.0
        assert first_started.wait(timeout=15.0)
        assert track.last_metadata["generated"]["reason"] == "refining"
        assert track.last_metadata["generated"]["label"] == PENDING_LABEL

        # Move through two newer poses while first worker is blocked.
        queue.submit("MOVE_FORWARD", 2)
        asyncio.run(track.recv())
        queue.submit("TURN_LEFT", 3)
        asyncio.run(track.recv())
        assert track.camera_pose.yaw_degrees == pytest.approx(60.0)
        assert track.last_metadata["action"] == "TURN_LEFT"
        assert track.last_metadata["generated"]["reason"] == "refining"

        first_release.set()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            asyncio.run(track.recv())
            if track.last_metadata["generated"]["reason"] == "refined":
                break
            time.sleep(0.02)

        assert len(calls) == 2
        assert track.last_metadata["action"] == "TURN_LEFT"
        assert track.last_metadata["generated"]["reason"] == "refined"
        assert track.last_metadata["generated"]["filled"] is True
    finally:
        first_release.set()
        track.stop()


def test_observed_pane_separation_and_renderer_only_follower_with_student():
    """Refined SceneVideoTrack keeps observed pixels/geometry clean; renderer-only
    follower renders the same pose without consuming actions or triggering refinement."""
    pytest.importorskip("torch")
    from models.dit.refine import GENERATED_REGION_LABEL

    model, _, _ = _tiny_refiner()
    model.refinement_sampler = "consistency"
    model.consistency_sigma_data = 0.7

    seen_inputs: list[np.ndarray] = []
    student_refiner = HoleRefiner(
        model=model,
        vae=_FakeVAE(),
        num_inference_steps=4,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
    )
    orig_refine = student_refiner.refine

    def spy_refine(rendered_rgb, action, *, pixel_mask=None):
        seen_inputs.append(rendered_rgb.copy())
        return orig_refine(rendered_rgb, action, pixel_mask=pixel_mask)

    student_refiner.refine = spy_refine  # type: ignore[method-assign]
    geometry = _plane_geometry()
    positions_before = geometry.positions.copy()
    colors_before = geometry.colors.copy()
    queue = ActionQueue()
    track = SceneVideoTrack(
        geometry, queue, width=64, height=64, fps=1000, refiner=student_refiner
    )
    bg = np.asarray(BACKGROUND, dtype=np.uint8)

    try:
        # Frame 0 at origin: no holes -> mask_empty, observed frame equals raw geometry.
        asyncio.run(track.recv())
        observed_origin = geometry.render(track.camera_pose, 64, 64)
        assert track.last_refinement is not None
        assert np.array_equal(track.last_refinement.frame, observed_origin)
        assert track.last_metadata["generated"]["reason"] == "mask_empty"

        # TURN_LEFT: refined track fills holes with paired consistency student (steps=4),
        # while renderer-only observed follower at the same pose stays raw/unfilled.
        queue.submit("TURN_LEFT", 1)
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            asyncio.run(track.recv())
            if (
                track.last_metadata is not None
                and track.last_metadata["generated"]["reason"] == "refined"
            ):
                break
            time.sleep(0.01)

        assert len(seen_inputs) == 1
        assert track.last_metadata["sampler"] == "consistency"
        assert track.last_metadata["num_inference_steps"] == 4
        assert track.last_metadata["generated"]["label"] == GENERATED_REGION_LABEL
        assert track.last_metadata["generated"]["filled"] is True

        # Renderer-only comparison follower reads the active pose without consuming actions or refining.
        observed_follower = geometry.render(track.camera_pose, 64, 64)
        holes = pixel_hole_mask(observed_follower)
        assert holes.any()
        assert queue.next() is None
        assert len(seen_inputs) == 1
        assert np.array_equal(seen_inputs[0], observed_follower)
        assert np.all(observed_follower[holes] == bg, axis=-1).all()
        assert np.array_equal(track.last_refinement.frame[~holes], observed_follower[~holes])
        assert not np.array_equal(track.last_refinement.frame[holes], observed_follower[holes])

        # Shared SceneGeometry arrays were never mutated by refinement.
        assert np.array_equal(geometry.positions, positions_before)
        assert np.array_equal(geometry.colors, colors_before)

        # RESET clears cached refined state so post-RESET observed/refined frames do not inherit old fill.
        assert len(track._completed_results) == 1
        queue.submit("RESET", 2)
        asyncio.run(track.recv())
        assert track._completed_results == {}
        assert track._pending_job is None
        post_reset_observed = geometry.render(track.camera_pose, 64, 64)
        assert np.array_equal(track.last_refinement.frame, post_reset_observed)
    finally:
        track.stop()


def test_configured_fps_bounded_queue_and_cache_with_observed_track():
    """Configured width/height/fps reach primary and observed tracks without unbounded
    refinement queueing or cache growth, while labels stay truthful across ticks."""
    from fractions import Fraction

    pytest.importorskip("torch")
    from models.dit.refine import GENERATED_REGION_LABEL

    model, _, _ = _tiny_refiner()
    model.refinement_sampler = "consistency"
    model.consistency_sigma_data = 0.7

    first_started = threading.Event()
    first_release = threading.Event()
    refine_calls: list[str] = []

    student_refiner = HoleRefiner(
        model=model,
        vae=_FakeVAE(),
        num_inference_steps=4,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
    )
    orig_refine = student_refiner.refine

    def gated_refine(rendered_rgb, action, *, pixel_mask=None):
        refine_calls.append(action)
        if len(refine_calls) == 1:
            first_started.set()
            assert first_release.wait(timeout=15.0)
        return orig_refine(rendered_rgb, action, pixel_mask=pixel_mask)

    student_refiner.refine = gated_refine  # type: ignore[method-assign]
    geometry = _plane_geometry()
    queue = ActionQueue()
    track = SceneVideoTrack(
        geometry, queue, width=96, height=96, fps=30, refiner=student_refiner
    )
    observed = track.build_observed_track()

    try:
        p0 = asyncio.run(track.recv())
        o0 = asyncio.run(observed.recv())
        assert (p0.width, p0.height, p0.time_base) == (96, 96, Fraction(1, 30))
        assert (o0.width, o0.height, o0.time_base) == (96, 96, Fraction(1, 30))
        assert track.last_metadata["generated"]["reason"] == "mask_empty"
        assert track.last_metadata["generated"]["label"] == NO_HOLE_LABEL

        # First hole pose blocks worker; subsequent rapid moves coalesce in _pending_job
        # (single slot, never an unbounded queue).
        queue.submit("TURN_LEFT", 1)
        asyncio.run(track.recv())
        assert first_started.wait(timeout=15.0)
        assert track.last_metadata["generated"]["reason"] == "refining"
        assert track.last_metadata["generated"]["label"] == PENDING_LABEL

        for seq in range(2, 10):
            queue.submit("MOVE_FORWARD" if seq % 2 == 0 else "TURN_LEFT", seq)
            asyncio.run(track.recv())
            assert track._pending_job is not None
            assert track.last_metadata["generated"]["reason"] == "refining"
            assert track.last_metadata["generated"]["label"] == PENDING_LABEL

        first_release.set()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            asyncio.run(track.recv())
            if track.last_metadata["generated"]["reason"] == "refined":
                break
            time.sleep(0.01)

        assert len(refine_calls) == 2
        assert track.last_metadata["generated"]["filled"] is True
        assert track.last_metadata["generated"]["label"] == GENERATED_REGION_LABEL
        assert track.last_metadata["sampler"] == "consistency"
        assert track.last_metadata["num_inference_steps"] == 4

        # Step through >16 unique poses and confirm _completed_results stays bounded <= 16.
        for seq in range(10, 32):
            queue.submit("MOVE_FORWARD", seq)
            asyncio.run(track.recv())
            done_deadline = time.monotonic() + 10.0
            while track._worker_active and time.monotonic() < done_deadline:
                time.sleep(0.005)
            assert len(track._completed_results) <= 16

        # Observed comparison track at 30 FPS stays unrefined at current pose.
        obs_frame = asyncio.run(observed.recv())
        assert (obs_frame.width, obs_frame.height) == (96, 96)
        raw = geometry.render(track.camera_pose, 96, 96)
        assert np.array_equal(np.asarray(obs_frame.to_image()), raw)

        # RESET increments _refinement_generation and clears cached refinement state.
        gen_before = track._refinement_generation
        queue.submit("RESET", 99)
        asyncio.run(track.recv())
        assert track._refinement_generation == gen_before + 1
        assert track._completed_results == {}
        assert track._pending_job is None
    finally:
        first_release.set()
        observed.stop()
        track.stop()


def test_official_student_env_pairing_and_mispaired_error(tmp_path, monkeypatch):
    """Official consistency student env (steps=4, noise=0.0, sampler=auto) passes and
    mis-paired student+steps=8 raises RefinementPairingError through build_scene_track."""
    torch = pytest.importorskip("torch")
    from backend.app.config import get_settings
    from models.dit.train import train_dit
    from models.dit.train_consistency import distill_consistency
    from models.vae.latent_io import save_latents

    scene_id = _write_renderable_scene(tmp_path / "uploads")
    ep_path = tmp_path / "ep_1001.npz"
    rng = np.random.default_rng(42)
    save_latents(
        ep_path,
        rng.standard_normal((8, 4, 16, 16), dtype=np.float32),
        np.arange(8, dtype=np.int64) % 8,
        np.arange(8, dtype=np.int64),
        0.18215,
        "stabilityai/sd-vae-ft-mse",
        "ep_1001",
    )
    teacher_ckpt = tmp_path / "teacher" / "dit_hm3d.pt"
    train_dit(
        [ep_path],
        steps=1,
        batch_size=2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=teacher_ckpt.parent,
        checkpoint_name=teacher_ckpt.name,
    )
    student_ckpt = tmp_path / "student" / "dit_hm3d_cd.pt"
    distill_consistency(
        teacher_ckpt,
        [ep_path],
        steps=1,
        batch_size=2,
        lr=1e-3,
        seed=42,
        n_timesteps=3,
        device="cpu",
        out_dir=student_ckpt.parent,
        checkpoint_name=student_ckpt.name,
    )

    class _FakeAE:
        def to(self, _device):
            return self

        def eval(self):
            return self

        def encode(self, x):
            return types.SimpleNamespace(
                latent_dist=types.SimpleNamespace(
                    mode=lambda: torch.zeros((x.shape[0], 4, 16, 16), dtype=x.dtype)
                )
            )

        def decode(self, z):
            return types.SimpleNamespace(
                sample=torch.zeros((z.shape[0], 3, 128, 128), dtype=z.dtype)
            )

    monkeypatch.setattr(
        "models.vae.sdvae.AutoencoderKL.from_pretrained",
        lambda *_args, **_kwargs: _FakeAE(),
    )
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})

    monkeypatch.setenv("WORLDFORGE_DIT_CHECKPOINT", str(student_ckpt))
    monkeypatch.setenv("WORLDFORGE_NUM_INFERENCE_STEPS", "4")
    monkeypatch.setenv("WORLDFORGE_HISTORY_NOISE_STD", "0.0")
    monkeypatch.setenv("WORLDFORGE_REFINEMENT_SAMPLER", "auto")
    get_settings.cache_clear()
    try:
        track = build_scene_track(scene_id, tmp_path / "uploads", ActionQueue())
        assert track is not None
        track._refiner.preload()
        assert track._refiner._configured_sampler() == "consistency"
        assert track._refiner.num_inference_steps == 4
        assert track._refiner.history_noise_std == 0.0
        refined = track._refiner.refine(_frame_with_right_hole(), "TURN_LEFT")
        assert refined.metadata["sampler"] == "consistency"
        assert refined.metadata["num_inference_steps"] == 4
        assert refined.metadata["generated"]["filled"] is True
        track.stop()

        # Mis-paired student + 8 steps is rejected via RefinementPairingError.
        monkeypatch.setenv("WORLDFORGE_NUM_INFERENCE_STEPS", "8")
        get_settings.cache_clear()
        mispaired_track = build_scene_track(
            scene_id, tmp_path / "uploads", ActionQueue()
        )
        assert mispaired_track is not None
        with pytest.raises(
            refinement_module.RefinementPairingError,
            match="requires num_inference_steps=4",
        ):
            mispaired_track._refiner.preload()
        mispaired_track.stop()
    finally:
        get_settings.cache_clear()




