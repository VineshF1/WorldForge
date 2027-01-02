import asyncio
import json

import numpy as np
import pytest
from aiortc import RTCPeerConnection
from aiortc.mediastreams import MediaStreamError
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import main as main_module
from backend.app import signaling
from backend.app.active_scene import set_active_scene
from backend.app.config import get_settings
from backend.app.main import app
from backend.app.render import ObservedGeometryTrack
from backend.app.signaling import (
    OfferRequest,
    _pong_for,
    close_all_peer_connections,
    handle_offer,
)
from reconstruction.scene import build_scene

client = TestClient(app)
SCENE_ID = "c" * 32


def _build_scene_dir(root, scene_id=SCENE_ID):
    scene_dir = root / scene_id
    scene_dir.mkdir(parents=True)
    Image.new("RGB", (96, 72), (80, 110, 140)).save(scene_dir / "source.png")
    rows, columns = np.mgrid[0:72, 0:96]
    depth = (
        (columns / 95) * 0.6 + (rows / 71) * 0.4
    ).astype(np.float32)
    np.save(scene_dir / "depth.npy", depth)
    build_scene(scene_dir, grid_long_side=16, texture_long_side=32, layers=3)
    return scene_dir


def _make_offer_sdp(video_sections):
    async def make():
        pc = RTCPeerConnection()
        try:
            for _ in range(video_sections):
                pc.addTransceiver("video", direction="recvonly")
            pc.createDataChannel("actions")
            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)
            return pc.localDescription.sdp
        finally:
            await pc.close()

    return asyncio.run(make())


@pytest.fixture()
def active_scene(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDFORGE_UPLOADS_DIR", str(tmp_path))
    monkeypatch.delenv("WORLDFORGE_DIT_CHECKPOINT", raising=False)
    get_settings.cache_clear()
    _build_scene_dir(tmp_path)
    set_active_scene(SCENE_ID)
    yield tmp_path
    get_settings.cache_clear()


def test_default_offer_stays_single_stream_with_two_video_sections(active_scene):
    sdp = _make_offer_sdp(2)

    async def scenario():
        answer = await handle_offer(OfferRequest(sdp=sdp, type="offer"))
        try:
            assert set(answer) == {"sdp", "type"}
            assert answer["type"] == "answer"
            assert answer["sdp"].count("m=video") == 2
            assert answer["sdp"].count("a=sendonly") == 1
            assert len(signaling._scene_tracks) == 1
            assert signaling._observed_tracks == set()
        finally:
            await close_all_peer_connections()

    asyncio.run(scenario())
    assert signaling._scene_tracks == set()
    assert signaling._observed_tracks == set()


def test_compare_mode_adds_observed_track_and_cleanup_stops_both(active_scene):
    sdp = _make_offer_sdp(2)

    async def scenario():
        answer = await handle_offer(
            OfferRequest(sdp=sdp, type="offer"), mode="compare"
        )
        assert set(answer) == {"sdp", "type"}
        assert answer["sdp"].count("m=video") == 2
        assert answer["sdp"].count("a=sendonly") == 2
        assert len(signaling._scene_tracks) == 1
        assert len(signaling._observed_tracks) == 1
        primary = next(iter(signaling._scene_tracks))
        observed = next(iter(signaling._observed_tracks))
        assert isinstance(observed, ObservedGeometryTrack)
        assert observed.scene_id == primary.scene_id

        await close_all_peer_connections()
        assert signaling._scene_tracks == set()
        assert signaling._observed_tracks == set()
        assert primary.stopped and observed.stopped
        with pytest.raises(MediaStreamError):
            await primary.recv()
        with pytest.raises(MediaStreamError):
            await observed.recv()

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["", "bogus", "COMPARE", "observed"])
def test_invalid_mode_keeps_single_stream(active_scene, mode):
    sdp = _make_offer_sdp(2)

    async def scenario():
        await handle_offer(OfferRequest(sdp=sdp, type="offer"), mode=mode)
        try:
            assert len(signaling._scene_tracks) == 1
            assert signaling._observed_tracks == set()
        finally:
            await close_all_peer_connections()

    asyncio.run(scenario())


def test_compare_mode_rejects_one_video_offer(active_scene):
    sdp = _make_offer_sdp(1)
    with pytest.raises(ValueError, match="two video sections"):
        asyncio.run(
            handle_offer(OfferRequest(sdp=sdp, type="offer"), mode="compare")
        )
    assert signaling._peer_connections == set()
    assert signaling._scene_tracks == set()
    assert signaling._observed_tracks == set()


def test_stop_scene_tracks_stops_primary_and_observed(active_scene):
    sdp = _make_offer_sdp(2)

    async def scenario():
        await handle_offer(
            OfferRequest(sdp=sdp, type="offer"), mode="compare"
        )
        primary = next(iter(signaling._scene_tracks))
        observed = next(iter(signaling._observed_tracks))
        signaling.stop_scene_tracks(SCENE_ID)
        assert signaling._scene_tracks == set()
        assert signaling._observed_tracks == set()
        assert primary.stopped and observed.stopped
        with pytest.raises(MediaStreamError):
            await observed.recv()
        await close_all_peer_connections()

    asyncio.run(scenario())


def test_offer_route_passes_mode_query_with_unchanged_body(monkeypatch):
    calls = []

    async def fake_handle_offer(request, *, mode=None):
        calls.append((request.model_dump(), mode))
        return {"sdp": "v=0\r\n", "type": "answer"}

    monkeypatch.setattr(main_module, "handle_offer", fake_handle_offer)
    response = client.post(
        "/offer?mode=compare",
        json={"sdp": "v=0\r\n", "type": "offer"},
    )
    assert response.status_code == 200
    assert response.json() == {"sdp": "v=0\r\n", "type": "answer"}
    response = client.post(
        "/offer",
        json={"sdp": "v=0\r\n", "type": "offer"},
    )
    assert response.status_code == 200
    assert calls == [
        ({"sdp": "v=0\r\n", "type": "offer"}, "compare"),
        ({"sdp": "v=0\r\n", "type": "offer"}, None),
    ]


def test_offer_missing_sdp_returns_422():
    response = client.post("/offer", json={"type": "offer"})
    assert response.status_code == 422


def test_offer_wrong_type_returns_422():
    response = client.post("/offer", json={"sdp": "v=0\r\n", "type": "answer"})
    assert response.status_code == 422


def test_offer_malformed_sdp_returns_400():
    response = client.post("/offer", json={"sdp": "not-sdp", "type": "offer"})
    assert response.status_code == 400


def test_failed_negotiation_closes_peer_connection():
    response = client.post(
        "/offer",
        json={
            "sdp": "v=0\r\nm=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n",
            "type": "offer",
        },
    )
    assert response.status_code == 400
    assert signaling._peer_connections == set()


def test_pong_for_ping_echoes_t_and_adds_server_t():
    pong = json.loads(_pong_for('{"type":"ping","t":1234.5}'))
    assert pong["type"] == "pong"
    assert pong["t"] == 1234.5
    assert isinstance(pong["server_t"], int)


def test_pong_for_non_dict_json_returns_none():
    assert _pong_for("123") is None
    assert _pong_for("null") is None
    assert _pong_for('"ping"') is None
