import asyncio
import json
import time
from typing import Literal

from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc import sdp as aio_sdp
from pydantic import BaseModel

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


async def handle_offer(request: OfferRequest) -> dict[str, str]:
    validate_offer_sdp(request.sdp)

    pc = RTCPeerConnection()
    track = DummyVideoTrack() if offers_video(request.sdp) else None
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
        @channel.on("message")
        def on_message(message) -> None:
            if not isinstance(message, str):
                return
            pong = _pong_for(message)
            if pong is not None:
                channel.send(pong)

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
