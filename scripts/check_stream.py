"""Receive the Day 4 dummy video track through a real WebRTC round trip."""

import asyncio
import sys
import time
from pathlib import Path

import aiohttp
from aiortc import RTCPeerConnection, RTCSessionDescription

SIGNALING_URL = "http://127.0.0.1:8000/offer"
FRAMES = 10
TIMEOUT = 15.0
OUTPUT = Path(__file__).resolve().parents[1] / "backend" / "tests" / "output"


async def run() -> int:
    pc = RTCPeerConnection()
    pc.addTransceiver("video", direction="recvonly")

    try:
        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)

        async with aiohttp.ClientSession() as session, session.post(
            SIGNALING_URL,
            json={"sdp": pc.localDescription.sdp, "type": "offer"},
        ) as response:
            if response.status != 200:
                print(f"FAIL: /offer returned {response.status}: {await response.text()}")
                return 1
            answer = await response.json()

        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
        )

        receiver = next(
            (r for r in pc.getReceivers() if r.track and r.track.kind == "video"), None
        )
        if receiver is None:
            print("FAIL: answered session has no video receiver")
            return 1

        first_at = 0.0
        last_at = 0.0
        frame = None
        for index in range(FRAMES):
            try:
                frame = await asyncio.wait_for(receiver.track.recv(), timeout=TIMEOUT)
            except TimeoutError:
                print(f"FAIL: no frame {index} within {TIMEOUT:.0f}s")
                return 1
            last_at = time.monotonic()
            if index == 0:
                first_at = last_at

        span = last_at - first_at
        if frame is None:
            print("FAIL: no frames received")
            return 1

        OUTPUT.mkdir(parents=True, exist_ok=True)
        path = OUTPUT / f"frame_{FRAMES - 1:03d}.png"
        frame.to_image().save(path)

        rate = (FRAMES - 1) / span if span > 0 else 0.0
        print(
            f"PASS: frames={FRAMES} resolution={frame.width}x{frame.height} "
            f"span={span:.2f}s rate={rate:.1f}fps"
        )
        print(f"saved {path}")
        return 0
    finally:
        await pc.close()


def main() -> int:
    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
