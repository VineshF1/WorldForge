"""Send 100 actions over the DataChannel and measure ack latency.

    python scripts/check_actions.py           # datachannel-only loop
    python scripts/check_actions.py --video   # same loop with the active scene track

``--video`` adds a video receiver so the backend attaches the active scene's
renderer track, then adds three single-action probes that time action -> next
frame metadata (the frame is paced at 10 FPS, so that gap includes the frame
wait, not just the ack).
"""

import argparse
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
PROBES = ("TURN_LEFT", "MOVE_FORWARD", "TURN_RIGHT")
PROBE_TIMEOUT = 5.0


def _percentile(sorted_ms: list[float], fraction: float) -> float:
    index = math.ceil(fraction * len(sorted_ms)) - 1
    return sorted_ms[max(0, index)]


async def run(with_video: bool = False) -> int:
    pc = RTCPeerConnection()
    if with_video:
        pc.addTransceiver("video", direction="recvonly")
    channel = pc.createDataChannel("actions")
    opened = asyncio.Event()
    acked = asyncio.Event()
    sent_at: dict[int, float] = {}
    acked_at: dict[int, float] = {}
    acks: dict[int, dict] = {}
    probe_acks: dict[int, dict] = {}
    frame_messages: list[tuple[float, dict]] = []
    frames_consumed = 0
    frame_times: list[float] = []
    frame_size = (0, 0)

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
        now = time.perf_counter()
        if payload.get("type") == "ack":
            seq = payload.get("seq")
            if seq in sent_at and seq not in acks:
                acks[seq] = payload
                acked_at[seq] = now
                if len(acks) == MESSAGES:
                    acked.set()
            else:
                probe_acks[seq] = payload
        elif payload.get("type") == "frame":
            frame_messages.append((now, payload))

    consumer: asyncio.Task | None = None

    async def consume_frames(track) -> None:
        nonlocal frames_consumed, frame_size
        while True:
            try:
                frame = await track.recv()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - stream ended or closed
                return
            frames_consumed += 1
            frame_times.append(time.perf_counter())
            frame_size = (frame.width, frame.height)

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

        if with_video:
            receiver = next(
                (
                    item
                    for item in pc.getReceivers()
                    if item.track and item.track.kind == "video"
                ),
                None,
            )
            if receiver is None:
                print("FAIL: answered session has no video receiver")
                return 1
            consumer = asyncio.create_task(consume_frames(receiver.track))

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

        if with_video:
            # Let the render loop drain queued picks and the last burst action.
            await asyncio.sleep(0.6)
            probe_latencies: list[float] = []
            probe_ack_latencies: list[float] = []
            for offset, action in enumerate(PROBES):
                seq = MESSAGES + 1 + offset
                sent = time.perf_counter()
                channel.send(
                    json.dumps(
                        {
                            "type": "action",
                            "action": action,
                            "seq": seq,
                            "t": seq * 10.0,
                        }
                    )
                )
                deadline = time.perf_counter() + PROBE_TIMEOUT
                while time.perf_counter() < deadline and seq not in probe_acks:
                    await asyncio.sleep(0.005)
                ack = probe_acks.get(seq)
                if ack is None or not ack.get("accepted"):
                    print(f"FAIL: probe seq={seq} action={action} not accepted")
                    return 1
                probe_ack_latencies.append((time.perf_counter() - sent) * 1000)
                frame_at: float | None = None
                deadline = time.perf_counter() + PROBE_TIMEOUT
                while time.perf_counter() < deadline:
                    match = next(
                        (
                            when
                            for when, payload in frame_messages
                            if when >= sent and payload.get("action") == action
                        ),
                        None,
                    )
                    if match is not None:
                        frame_at = match
                        break
                    await asyncio.sleep(0.005)
                if frame_at is None:
                    print(
                        f"FAIL: no frame metadata for probe "
                        f"seq={seq} action={action}; upload an active scene first"
                    )
                    return 1
                probe_latencies.append((frame_at - sent) * 1000)

            await asyncio.sleep(0.15)
            if frames_consumed:
                fps = 0.0
                if len(frame_times) > 1:
                    span = frame_times[-1] - frame_times[0]
                    if span > 0:
                        fps = (len(frame_times) - 1) / span
                detail = (
                    f"frames={frames_consumed} "
                    f"resolution={frame_size[0]}x{frame_size[1]} fps={fps:.1f}"
                )
                if probe_latencies:
                    probe_sorted = sorted(probe_latencies)
                    detail += (
                        f" action_to_frame_ms(count={len(probe_sorted)},"
                        f"p50={_percentile(probe_sorted, 0.50):.1f},"
                        f"p95={_percentile(probe_sorted, 0.95):.1f},"
                        f"max={probe_sorted[-1]:.1f})"
                    )
                    if probe_ack_latencies:
                        acks_sorted = sorted(probe_ack_latencies)
                        detail += f" probe_ack_max={acks_sorted[-1]:.2f}ms"
                else:
                    detail += " action_to_frame=not measured"
                labels = {
                    (payload.get("generated") or {}).get("label")
                    for _, payload in frame_messages
                    if isinstance(payload.get("generated"), dict)
                }
                labels.discard(None)
                if labels:
                    detail += " labels=" + json.dumps(sorted(labels))
                print(f"SCENE: {detail}")
            else:
                print("FAIL: no video frames received; active scene track missing")
                return 1
        return 0
    finally:
        if consumer is not None:
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
        await pc.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--video",
        action="store_true",
        help="offer a video receiver to measure through the active scene track",
    )
    args = parser.parse_args(argv)
    return asyncio.run(run(with_video=args.video))


if __name__ == "__main__":
    sys.exit(main())
