"""Day 22 parity harness: optional Rust renderer vs authoritative Python.

The Python implementation in ``backend.app.scene_geometry`` and
``backend.app.hole_mask`` stays authoritative. These tests compare exact float
projection values and exact uint8 frame bytes for fixture poses, including
far-to-near paint order, radius buckets, and ``np.rint`` rounding. When the
optional extension is not installed the parity tests skip and the Python
fallback test still proves the reference path does not require it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from backend.app.hole_mask import pixel_hole_mask
from backend.app.scene_geometry import (
    MAX_SPLAT_RADIUS,
    SPLAT_RADIUS,
    CameraPose,
    SceneGeometry,
)


def _rust_module():
    return pytest.importorskip(
        "worldforge_renderer",
        reason="optional Rust renderer extension is not built",
    )


def _fixture_geometry() -> SceneGeometry:
    grid_w, grid_h = 24, 18
    xs = np.linspace(-0.8, 0.8, grid_w, dtype=np.float32)
    ys = np.linspace(-0.6, 0.6, grid_h, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    zz = (-2.0 + 0.25 * xx + 0.1 * yy).astype(np.float32)
    positions = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3).astype(np.float32)

    colors = np.empty((positions.shape[0], 3), dtype=np.uint8)
    cols = np.tile(np.arange(grid_w), grid_h)
    rows = np.repeat(np.arange(grid_h), grid_w)
    colors[:, 0] = (cols * 9 + rows * 3) % 256
    colors[:, 1] = (rows * 11 + 40) % 256
    colors[:, 2] = (cols * 5 + rows * 7 + 20) % 256
    return SceneGeometry(
        positions=positions,
        colors=colors,
        vertical_fov_degrees=60.0,
        grid=(grid_w, grid_h),
    )


def _poses() -> list[CameraPose]:
    poses = [CameraPose()]
    for action in (
        "TURN_LEFT",
        "TURN_RIGHT",
        "MOVE_FORWARD",
        "MOVE_BACKWARD",
        "TURN_LEFT",
        "MOVE_FORWARD",
        "RESET",
    ):
        pose = CameraPose()
        pose.apply(action)
        poses.append(pose)
    combined = CameraPose()
    for action in ("TURN_LEFT", "MOVE_FORWARD", "TURN_LEFT", "MOVE_FORWARD"):
        combined.apply(action)
    poses.append(combined)
    poses.append(CameraPose(x=0.2, y=0.0, z=-0.3, yaw_degrees=17.5))
    poses.append(CameraPose(yaw_degrees=180.0))
    return poses


def _rust_render(rust, geometry, pose, width, height):
    grid_w = geometry.grid[0] if geometry.grid is not None else None
    grid_h = geometry.grid[1] if geometry.grid is not None else None
    return rust.render(
        np.ascontiguousarray(geometry.positions, dtype=np.float32),
        np.ascontiguousarray(geometry.colors, dtype=np.uint8),
        grid_w=grid_w,
        grid_h=grid_h,
        x=pose.x,
        y=pose.y,
        z=pose.z,
        yaw_degrees=pose.yaw_degrees,
        vertical_fov_degrees=geometry.vertical_fov_degrees,
        width=width,
        height=height,
    )


def test_project_matches_python_exactly_for_fixture_poses():
    rust = _rust_module()
    geometry = _fixture_geometry()
    for pose in _poses():
        for width, height in ((128, 128), (320, 200)):
            expected = geometry.project(pose, width, height)
            projected = rust.project(
                geometry.positions,
                x=pose.x,
                y=pose.y,
                z=pose.z,
                yaw_degrees=pose.yaw_degrees,
                vertical_fov_degrees=geometry.vertical_fov_degrees,
                width=width,
                height=height,
            )
            assert projected.dtype == np.float32
            assert projected.shape == expected.shape
            assert np.array_equal(projected, expected)
            assert projected.tobytes() == expected.tobytes()


def test_render_matches_python_exact_uint8_bytes():
    rust = _rust_module()
    geometry = _fixture_geometry()
    saw_hole = False
    for pose in _poses():
        expected = geometry.render(pose, 128, 128)
        frame = _rust_render(rust, geometry, pose, 128, 128)
        assert frame.dtype == np.uint8
        assert frame.shape == (128, 128, 3)
        assert np.array_equal(frame, expected)
        assert frame.tobytes() == expected.tobytes()
        saw_hole |= bool(pixel_hole_mask(expected).any())
    assert saw_hole, "fixture poses should expose unobserved geometry"

    # Default 512x512 height exercises the reference radius scaling.
    pose = CameraPose()
    pose.apply("TURN_LEFT")
    expected = geometry.render(pose, 512, 512)
    frame = _rust_render(rust, geometry, pose, 512, 512)
    assert frame.tobytes() == expected.tobytes()


def test_radius_rules_match_python_including_ties_and_grid_fallback():
    rust = _rust_module()
    geometry = _fixture_geometry()
    projected = geometry.project(CameraPose(), 256, 256)
    expected = geometry._splat_radii(projected, 256, 256)
    radii = rust.splat_radii(
        projected,
        grid_w=geometry.grid[0],
        grid_h=geometry.grid[1],
        height=256,
    )
    assert radii.dtype == np.int32
    assert np.array_equal(radii, expected)

    # No grid, mismatched grid, and degenerate grid all use the fallback.
    for grid in (None, (4, 5), (1, 24)):
        geometry_without_grid = SceneGeometry(
            geometry.positions,
            geometry.colors,
            geometry.vertical_fov_degrees,
            grid=grid,
        )
        expected = geometry_without_grid._splat_radii(projected, 256, 256)
        if grid is None:
            radii = rust.splat_radii(projected, height=256)
        else:
            radii = rust.splat_radii(
                projected, grid_w=grid[0], grid_h=grid[1], height=256
            )
        assert np.array_equal(radii, expected)

    # Height scaling uses Python round ties-to-even: 768 * 3/512 = 4.5 -> 4
    # and 768 * 12/512 = 18 exactly.
    single = np.array([0.0, 0.0, -2.0], dtype=np.float32)
    fallback_radii = rust.splat_radii(single.reshape(1, 3), height=768)
    assert int(fallback_radii[0]) == round(SPLAT_RADIUS * 768 / 512)
    assert int(fallback_radii[0]) == 4
    assert round(MAX_SPLAT_RADIUS * 768 / 512) == 18


def test_rint_half_to_even_pixel_rounding_matches_python():
    rust = _rust_module()
    width = height = 256
    focal = 0.5 * height / np.tan(np.radians(60.0) / 2.0)
    # center is 127.5; this puts u and v at 128.5, which np.rint sends to 128.
    offset = 1.0 * 2.0 / focal
    geometry = SceneGeometry(
        positions=np.array([[offset, -offset, -2.0]], dtype=np.float32),
        colors=np.array([[77, 88, 99]], dtype=np.uint8),
        vertical_fov_degrees=60.0,
        grid=None,
    )
    projected = geometry.project(CameraPose(), width, height)
    assert float(projected[0, 0]) == pytest.approx(128.5, abs=1e-4)
    assert float(projected[0, 1]) == pytest.approx(128.5, abs=1e-4)

    expected = geometry.render(CameraPose(), width, height)
    frame = _rust_render(rust, geometry, CameraPose(), width, height)
    assert frame.tobytes() == expected.tobytes()
    # np.rint(128.5) is 128, so the radius-2 disc is centered at (128, 128).
    assert tuple(expected[128, 128]) == (77, 88, 99)
    assert tuple(expected[126, 128]) == (77, 88, 99)
    assert tuple(expected[128, 126]) == (77, 88, 99)


def test_far_to_near_paint_order_matches_python():
    rust = _rust_module()
    width = height = 32
    geometry = SceneGeometry(
        positions=np.array(
            [[0.0, 0.0, -3.0], [0.0, 0.0, -1.0]], dtype=np.float32
        ),
        colors=np.array([[200, 10, 10], [10, 200, 10]], dtype=np.uint8),
        vertical_fov_degrees=60.0,
        grid=None,
    )
    expected = geometry.render(CameraPose(), width, height)
    frame = _rust_render(rust, geometry, CameraPose(), width, height)
    assert frame.tobytes() == expected.tobytes()
    assert tuple(expected[16, 16]) == (10, 200, 10)


def test_pixel_hole_mask_matches_python_exactly():
    rust = _rust_module()
    geometry = _fixture_geometry()
    pose = CameraPose()
    pose.apply("TURN_LEFT")
    image = geometry.render(pose, 96, 96)
    expected = pixel_hole_mask(image)
    mask = rust.pixel_hole_mask(image)
    assert mask.dtype == np.bool_
    assert mask.shape == expected.shape
    assert np.array_equal(mask, expected)

    edge = np.zeros((16, 16, 3), dtype=np.uint8)
    edge[0, 0] = (12, 13, 14)
    edge[1, 1] = (12, 13, 15)
    edge[2, 2] = (13, 13, 14)
    edge[3, 3] = (12, 13, 14)
    assert np.array_equal(rust.pixel_hole_mask(edge), pixel_hole_mask(edge))


def test_rust_extension_does_not_change_python_reference():
    geometry = _fixture_geometry()
    pose = CameraPose()
    pose.apply("TURN_LEFT")
    frame = geometry.render(pose, 128, 128)
    mask = pixel_hole_mask(frame)
    assert frame.shape == (128, 128, 3)
    assert frame.dtype == np.uint8
    assert mask.any()
    assert not np.array_equal(frame, geometry.render(CameraPose(), 128, 128))


def test_python_fallback_renders_without_extension():
    repo_root = Path(__file__).resolve().parents[2]
    code = """
import sys

class _BlockExtension:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'worldforge_renderer' or fullname.startswith('worldforge_renderer.'):
            raise ImportError('blocked optional extension')
        return None

sys.meta_path.insert(0, _BlockExtension())
import numpy as np
from backend.app.hole_mask import pixel_hole_mask
from backend.app.scene_geometry import CameraPose, SceneGeometry

geometry = SceneGeometry(
    np.array([[0.0, 0.0, -2.0]], dtype=np.float32),
    np.array([[9, 8, 7]], dtype=np.uint8),
    60.0,
)
frame = geometry.render(CameraPose(), 32, 32)
assert frame.shape == (32, 32, 3)
assert frame.dtype == np.uint8
assert tuple(frame[16, 16]) == (9, 8, 7)
assert pixel_hole_mask(frame).any()
assert 'worldforge_renderer' not in sys.modules
print('python-fallback-ok')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "python-fallback-ok" in result.stdout
