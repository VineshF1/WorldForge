"""Send 100 actions over the DataChannel and measure ack latency."""

import asyncio
import json
import math
import sys
import time

import aiohttp
from aiortc import RTCPeerConnection, RTCSessionDescription

SIGNALING_URL = "http://127.0.0.1:8000/offer"
TIMEOUT = 20.0
MESSAGES = 100
# A human presses keys far slower than this; sending back to back measures the
# harness saturating the channel (100ms+), not the server's ack latency.
SEND_GAP = 0.01
ACTIONS = (
    "NONE",
    "MOVE_FORWARD",
    "TURN_LEFT",
    "PICK_OBJECT",
    "MOVE_BACKWARD",
    "STOP",
    "RESET",
)


def _percentile(sorted_ms: list[float], fraction: float) -> float:
    index = math.ceil(fraction * len(sorted_ms)) - 1
    return sorted_ms[max(0, index)]


async def run() -> int:
    pc = RTCPeerConnection()
    channel = pc.createDataChannel("actions")
    opened = asyncio.Event()
    acked = asyncio.Event()
    sent_at: dict[int, float] = {}
    acked_at: dict[int, float] = {}
    acks: dict[int, dict] = {}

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
        if payload.get("type") != "ack":
            return
        seq = payload.get("seq")
        if seq in sent_at and seq not in acks:
            acks[seq] = payload
            acked_at[seq] = time.perf_counter()
            if len(acks) == MESSAGES:
                acked.set()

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

        try:
            await asyncio.wait_for(opened.wait(), timeout=TIMEOUT)
        except TimeoutError:
            print(f"FAIL: DataChannel did not open within {TIMEOUT:.0f}s")
            return 1

        for index in range(MESSAGES):
            seq = index + 1
            action = ACTIONS[index % len(ACTIONS)]
            sent_at[seq] = time.perf_counter()
            channel.send(
                json.dumps(
                    {"type": "action", "action": action, "seq": seq, "t": seq * 10.0}
                )
            )
            await asyncio.sleep(SEND_GAP)

        try:
            await asyncio.wait_for(acked.wait(), timeout=TIMEOUT)
        except TimeoutError:
            print(f"FAIL: {len(acks)}/{MESSAGES} acks within {TIMEOUT:.0f}s")
            return 1

        rejected = [ack for ack in acks.values() if not ack.get("accepted")]
        if rejected:
            print(f"FAIL: {len(rejected)} rejected acks, first={rejected[0]}")
            return 1

        latencies = sorted(
            (acked_at[seq] - sent_at[seq]) * 1000 for seq in acks
        )
        print(
            f"PASS: acks={len(acks)} accepted={len(acks)} "
            f"p50={_percentile(latencies, 0.50):.2f}ms "
            f"p95={_percentile(latencies, 0.95):.2f}ms "
            f"max={latencies[-1]:.2f}ms"
        )
        return 0
    finally:
        await pc.close()


def main() -> int:
    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
