import asyncio
import json
import sys

import aiohttp
from aiortc import RTCPeerConnection, RTCSessionDescription

SIGNALING_URL = "http://127.0.0.1:8000/offer"
TIMEOUT = 10.0


async def run() -> int:
    pc = RTCPeerConnection()
    channel = pc.createDataChannel("actions")
    opened = asyncio.Event()
    pong: asyncio.Future = asyncio.get_running_loop().create_future()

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
        if payload.get("type") == "pong" and not pong.done():
            pong.set_result(payload)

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

        ping_t = 1234.5
        channel.send(json.dumps({"type": "ping", "t": ping_t}))

        try:
            payload = await asyncio.wait_for(pong, timeout=TIMEOUT)
        except TimeoutError:
            print(f"FAIL: no pong within {TIMEOUT:.0f}s")
            return 1

        assert payload.get("t") == ping_t, payload
        assert isinstance(payload.get("server_t"), int), payload
        print(
            "PASS: datachannel=actions "
            f"pong_t={payload['t']} server_t={payload['server_t']}"
        )
        return 0
    finally:
        await pc.close()


def main() -> int:
    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
