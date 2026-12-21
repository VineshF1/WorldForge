import asyncio
import json
import time
from pathlib import Path
from typing import Any, Literal

from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc import sdp as aio_sdp
from aiortc.exceptions import InvalidStateError
from pydantic import BaseModel

from .actions import ActionQueue
from .active_scene import get_active_scene_id
from .config import get_settings
from .render import SceneVideoTrack, build_scene_track
from .tracks import DummyVideoTrack

_peer_connections: set[RTCPeerConnection] = set()


class OfferRequest(BaseModel):
    sdp: str
    type: Literal["offer"]


def validate_offer_sdp(value: str) -> None:
    """Reject SDP aiortc's lenient parser would accept as an empty session."""
    description = aio_sdp.SessionDescription.parse(value)
    if not description.media:
        raise ValueError("SDP has no media sections")


def offers_video(value: str) -> bool:
    """True when the offer has a video section to attach the dummy track to.

    A datachannel-only offer must not gain one: an answer may not add media
    sections, and aiortc raises when it tries.
    """
    description = aio_sdp.SessionDescription.parse(value)
    return any(section.kind == "video" for section in description.media)


def video_track_for(
    sdp: str,
    queue: ActionQueue,
    uploads_dir: Path | None = None,
) -> VideoStreamTrack | None:
    """Return the active scene renderer, or the Week 1 dummy as a fallback."""
    if not offers_video(sdp):
        return None
    if uploads_dir is None:
        uploads_dir = get_settings().uploads_dir
    track = build_scene_track(get_active_scene_id(), uploads_dir, queue)
    return track if track is not None else DummyVideoTrack()


def _server_t() -> int:
    return int(time.time() * 1000)


def _pong_for(message: str) -> str | None:
    try:
        payload = json.loads(message)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or payload.get("type") != "ping":
        return None
    return json.dumps(
        {"type": "pong", "t": payload.get("t"), "server_t": _server_t()}
    )


def _ack(seq: object, *, accepted: bool, error: str | None = None) -> str:
    payload: dict[str, object] = {
        "type": "ack",
        "seq": seq,
        "server_t": _server_t(),
        "accepted": accepted,
    }
    if error is not None:
        payload["error"] = error
    return json.dumps(payload)


def _action_ack(queue: ActionQueue, message: str) -> str | None:
    """Ack an action message; ``None`` means the message was not for us."""
    try:
        payload = json.loads(message)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or payload.get("type") != "action":
        return None

    seq = payload.get("seq")
    try:
        queue.submit(payload.get("action"), seq)
    except (TypeError, ValueError) as exc:
        return _ack(seq, accepted=False, error=str(exc))
    return _ack(seq, accepted=True)


def attach_frame_metadata(track: SceneVideoTrack, channel: Any) -> None:
    """Stream frame refinement metadata over an open DataChannel."""
    def send_frame_metadata(metadata: dict[str, object]) -> None:
        if channel.readyState != "open":
            return
        try:
            channel.send(json.dumps(metadata))
        except (ConnectionError, InvalidStateError, OSError, RuntimeError, ValueError):
            # The peer can close between the state check and the send.
            return

    track.set_frame_callback(send_frame_metadata)

    @channel.on("close")
    def on_close() -> None:
        track.set_frame_callback(None)


async def handle_offer(request: OfferRequest) -> dict[str, str]:
    validate_offer_sdp(request.sdp)

    pc = RTCPeerConnection()
    queue = ActionQueue()
    track = video_track_for(request.sdp, queue)
    _peer_connections.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange() -> None:
        if pc.connectionState in {"failed", "closed", "disconnected"}:
            if track is not None:
                track.stop()
            _peer_connections.discard(pc)
            if pc.connectionState != "closed":
                await pc.close()

    @pc.on("datachannel")
    def on_datachannel(channel) -> None:
        if isinstance(track, SceneVideoTrack):
            attach_frame_metadata(track, channel)

        @channel.on("message")
        def on_message(message) -> None:
            if not isinstance(message, str):
                return
            pong = _pong_for(message)
            if pong is not None:
                channel.send(pong)
                return
            ack = _action_ack(queue, message)
            if ack is not None:
                channel.send(ack)

    negotiated = False
    try:
        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=request.sdp, type="offer")
        )
        if track is not None:
            pc.addTrack(track)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        negotiated = True
    finally:
        if not negotiated:
            if track is not None:
                track.stop()
            _peer_connections.discard(pc)
            await pc.close()

    return {"sdp": pc.localDescription.sdp, "type": "answer"}


async def close_all_peer_connections() -> None:
    connections = list(_peer_connections)
    _peer_connections.clear()
    await asyncio.gather(
        *(pc.close() for pc in connections), return_exceptions=True
    )
