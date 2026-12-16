
"""Prove the Week 1 deliverables are in place, in one command.

    python -m scripts.check_week1             # layout only, the CI mode
    python -m scripts.check_week1 --network   # needs uvicorn on 127.0.0.1:8000 and frontend/dist
    python -m scripts.check_week1 --data      # needs dataset/raw and dataset/processed/latents
    python -m scripts.check_week1 --full      # layout + network + data

Every row prints CHECK | STATUS | DETAIL. The exit code is 1 when any row fails.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

from dataset.validate import validate_manifest
from models.vae.latent_io import REQUIRED_KEYS

ROOT = Path(__file__).resolve().parents[1]
SIGNALING_URL = "http://127.0.0.1:8000"
FRAMES = 10
TIMEOUT = 20.0
CLOSE_TIMEOUT = 5.0


LAYOUT = {
    "backend": [
        "backend/app/main.py",
        "backend/app/signaling.py",
        "backend/app/actions.py",
        "backend/tests/test_signaling.py",
    ],
    "dataset": [
        "dataset/manifest.json",
        "dataset/manifest.py",
        "dataset/validate.py",
        "dataset/validate_actions.py",
    ],
    "models": [
        "models/vae/latent_io.py",
        "models/vae/sdvae.py",
        "models/vae/metrics.py",
    ],
    "training": [
        "training/__init__.py",
        "training/dataset.py",
        "training/tests/test_dataset.py",
    ],
    "frontend": [
        "frontend/package.json",
        "frontend/src/main.tsx",
        "frontend/src/components/VideoStage.tsx",
    ],
    "scripts": [
        "scripts/check_actions.py",
        "scripts/check_stream.py",
        "scripts/check_vae.py",
    ],
    "requirements": ["requirements/base.txt", "requirements/model.txt"],
}

Row = tuple[str, str, str]


def _row(name: str, ok: bool, detail: str) -> Row:
    return (name, "PASS" if ok else "FAIL", detail)


def _consume_task_result(task: asyncio.Task) -> None:
    """Retrieve and log a completed cleanup task's exception."""
    if task.cancelled():
        return

    exc = task.exception()
    if exc is not None:
        print(f"WARNING: WebRTC cleanup raised {type(exc).__name__}: {exc}")


async def _safe_close(pc) -> None:
    """Close a peer connection without allowing cleanup to hang the checker."""
    close_task = asyncio.create_task(pc.close())
    _done, pending = await asyncio.wait(
        {close_task},
        timeout=CLOSE_TIMEOUT,
    )

    if pending:
        close_task.cancel()
        close_task.add_done_callback(_consume_task_result)
        print(
            f"WARNING: WebRTC peer cleanup exceeded "
            f"{CLOSE_TIMEOUT:.0f}s; continuing smoke checks."
        )
        return

    _consume_task_result(close_task)


def check_layout() -> list[Row]:
    rows: list[Row] = []
    for group, files in LAYOUT.items():
        missing = [name for name in files if not (ROOT / name).is_file()]
        detail = f"{len(files)} files" if not missing else "missing " + ", ".join(missing)
        rows.append(_row(f"layout:{group}", not missing, detail))
    return rows


def check_data() -> list[Row]:
    manifest_path = ROOT / "dataset" / "manifest.json"
    raw_root = ROOT / "dataset" / "raw"
    rows: list[Row] = []

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        rows.append(_row("data:manifest", False, f"cannot read {manifest_path.name}: {exc}"))
        manifest = None

    if manifest is not None:
        errors = validate_manifest(manifest, raw_root)
        detail = "valid" if not errors else f"{len(errors)} error(s): {errors[0]}"
        rows.append(_row("data:manifest", not errors, detail))

    episodes = manifest.get("episodes", []) if isinstance(manifest, dict) else []
    long_enough = [
        episode
        for episode in episodes
        if isinstance(episode, dict)
        and isinstance(episode.get("num_frames"), int)
        and episode["num_frames"] >= 60
        and isinstance(episode.get("dir"), str)
        and (raw_root / episode["dir"]).is_dir()
    ]
    passed = len(long_enough) >= 2
    detail = (
        f"{len(long_enough)} episode(s) on disk with >=60 frames"
        if passed
        else f"{len(long_enough)} of {len(episodes)} episode(s) exist on disk with >=60 frames"
    )
    rows.append(_row("data:episodes", passed, detail))

    rows.append(_check_latents(manifest))
    return rows


def _check_latents(manifest) -> Row:
    latent_dir = ROOT / "dataset" / "processed" / "latents"
    files = sorted(latent_dir.glob("*.npz")) if latent_dir.is_dir() else []
    if not files:
        return _row("data:latents", False, f"no .npz under {latent_dir.relative_to(ROOT)}")

    path = files[0]
    try:
        with np.load(path, allow_pickle=False) as archive:
            missing = [key for key in REQUIRED_KEYS if key not in archive.files]
            if missing:
                return _row("data:latents", False, f"{path.name} missing {missing}")
            latents = archive["latents"]
            actions = archive["actions"]
            frame_indices = archive["frame_indices"]
            vae_model = archive["vae_model"]
    except (OSError, ValueError) as exc:
        return _row("data:latents", False, f"{path.name}: {exc}")

    problems: list[str] = []
    if latents.ndim != 4:
        return _row(
            "data:latents",
            False,
            f"{path.name}: latents shape {latents.shape} is not [T, 4, h, w]",
        )
    if actions.ndim != 1 or frame_indices.ndim != 1:
        return _row(
            "data:latents",
            False,
            f"{path.name}: actions and frame_indices must be 1D",
        )
    if latents.shape[1] != 4:
        problems.append(f"latents shape {latents.shape} is not [T, 4, h, w]")
    if latents.dtype != np.float32:
        problems.append(f"latents dtype {latents.dtype} is not float32")
    if actions.shape != frame_indices.shape:
        problems.append(f"actions {actions.shape} vs frame_indices {frame_indices.shape}")
    if actions.shape[0] != latents.shape[0]:
        problems.append(f"{latents.shape[0]} latents vs {actions.size} actions")
    if actions.dtype != np.int64 or frame_indices.dtype != np.int64:
        problems.append("actions and frame_indices must be int64")
    if not np.array_equal(frame_indices, np.arange(frame_indices.size)):
        problems.append("frame_indices is not 0..T-1")
    frame_size = manifest.get("frame_size") if isinstance(manifest, dict) else None
    if isinstance(frame_size, list) and len(frame_size) == 2:
        expected = (frame_size[1] // 8, frame_size[0] // 8)
        if latents.shape[2:] != expected:
            problems.append(f"latent spatial {latents.shape[2:]} vs {expected}")
    if vae_model.size != 1:
        problems.append("vae_model is not a scalar")

    detail = f"{path.name} {tuple(latents.shape)}"
    if problems:
        detail = f"{path.name}: {problems[0]}"
    return _row("data:latents", not problems, detail)


async def _post_offer(session, pc):
    async with session.post(
        f"{SIGNALING_URL}/offer",
        json={"sdp": pc.localDescription.sdp, "type": "offer"},
    ) as response:
        if response.status != 200:
            raise RuntimeError(f"/offer returned {response.status}: {await response.text()}")
        return await response.json()


async def _check_health() -> Row:
    import aiohttp

    try:
        async with (
            aiohttp.ClientSession() as session,
            session.get(f"{SIGNALING_URL}/health", timeout=TIMEOUT) as response,
        ):
            body = await response.json(content_type=None)
            status = body.get("status") if isinstance(body, dict) else None
            return _row("network:health", response.status == 200, f"{response.status} status={status}")
    except (aiohttp.ClientError, OSError) as exc:
        return _row("network:health", False, f"{exc}; start uvicorn first")


async def _check_video() -> Row:
    import aiohttp
    from aiortc import RTCPeerConnection, RTCSessionDescription

    pc = RTCPeerConnection()
    pc.addTransceiver("video", direction="recvonly")
    try:
        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        async with aiohttp.ClientSession() as session:
            answer = await _post_offer(session, pc)
        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
        )

        receiver = next(
            (item for item in pc.getReceivers() if item.track and item.track.kind == "video"),
            None,
        )
        if receiver is None:
            return _row("network:video", False, "answered session has no video receiver")

        frame = None
        first_at = 0.0
        last_at = 0.0
        for index in range(FRAMES):
            frame = await asyncio.wait_for(receiver.track.recv(), timeout=TIMEOUT)
            last_at = time.monotonic()
            if index == 0:
                first_at = last_at
        if frame is None:
            return _row("network:video", False, "no frames received")

        span = last_at - first_at
        rate = (FRAMES - 1) / span if span > 0 else 0.0
        detail = f"{FRAMES} frames {frame.width}x{frame.height} {rate:.1f}fps"
        return _row("network:video", True, detail)
    except TimeoutError:
        return _row("network:video", False, f"no frame within {TIMEOUT:.0f}s")
    except (aiohttp.ClientError, OSError, RuntimeError) as exc:
        return _row("network:video", False, f"{exc}; start uvicorn first")
    finally:
        await _safe_close(pc)


async def _check_action() -> Row:
    import aiohttp
    from aiortc import RTCPeerConnection, RTCSessionDescription

    pc = RTCPeerConnection()
    channel = pc.createDataChannel("actions")
    opened = asyncio.Event()
    acked = asyncio.Event()
    acks: list[dict] = []

    @channel.on("open")
    def on_open() -> None:
        opened.set()

    @channel.on("message")
    def on_message(message) -> None:
        if not isinstance(message, str):
            return
        try:
            payload = json.loads(message)
        except json.JSONDecodeError:
            return
        if isinstance(payload, dict) and payload.get("type") == "ack":
            acks.append(payload)
            acked.set()

    try:
        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        async with aiohttp.ClientSession() as session:
            answer = await _post_offer(session, pc)
        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
        )

        await asyncio.wait_for(opened.wait(), timeout=TIMEOUT)
        channel.send(json.dumps({"type": "action", "action": "MOVE_FORWARD", "seq": 1, "t": 0.0}))
        await asyncio.wait_for(acked.wait(), timeout=TIMEOUT)

        ack = acks[0]
        passed = ack.get("seq") == 1 and ack.get("accepted") is True
        detail = f"seq={ack.get('seq')} accepted={ack.get('accepted')}"
        if ack.get("error"):
            detail += f" error={ack['error']}"
        return _row("network:action", passed, detail)
    except TimeoutError:
        return _row("network:action", False, f"no ack within {TIMEOUT:.0f}s")
    except (aiohttp.ClientError, OSError, RuntimeError) as exc:
        return _row("network:action", False, f"{exc}; start uvicorn first")
    finally:
        await _safe_close(pc)


def _check_frontend() -> Row:
    dist = ROOT / "frontend" / "dist" / "index.html"
    return _row(
        "network:frontend",
        dist.is_file(),
        f"{dist.relative_to(ROOT)}" if dist.is_file() else "run npm run build",
    )


async def check_network() -> list[Row]:
    return [
        await _check_health(),
        await _check_video(),
        await _check_action(),
        _check_frontend(),
    ]


def _print_table(rows: list[Row]) -> None:
    header = ("CHECK", "STATUS", "DETAIL")
    widths = [max(len(row[column]) for row in [header, *rows]) for column in range(3)]
    for row in [header, *rows]:
        print(" | ".join(cell.ljust(widths[column]) for column, cell in enumerate(row)).rstrip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layout", action="store_true", help="source files that must exist (default)")
    parser.add_argument("--network", action="store_true", help="health, video, action ack, frontend build")
    parser.add_argument("--data", action="store_true", help="manifest, episodes, latents")
    parser.add_argument("--full", action="store_true", help="layout + network + data")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.full:
        modes = {"layout": True, "network": True, "data": True}
    elif args.layout or args.network or args.data:
        modes = {"layout": args.layout, "network": args.network, "data": args.data}
    else:
        modes = {"layout": True, "network": False, "data": False}

    rows: list[Row] = []
    if modes["layout"]:
        rows += check_layout()
    if modes["network"]:
        rows += asyncio.run(check_network())
    if modes["data"]:
        rows += check_data()

    _print_table(rows)
    failed = [row for row in rows if row[1] != "PASS"]
    print(f"\n{len(rows) - len(failed)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
