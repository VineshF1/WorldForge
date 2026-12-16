# WorldForge Frontend

The React + TypeScript frontend for **WorldForge - Action-Conditioned Generative World Model Simulator**.

## Requirements

- Node.js 20.19+ or 22.12+
- npm
- Python backend for WebRTC signaling and video streaming

## Installation

From the `frontend/` directory:

```bash
npm install
```

## Environment Configuration

Create a `.env` file inside `frontend/`.

```env
VITE_SIGNALING_URL=http://127.0.0.1:8000
```

See `.env.example` for the template.

The signaling URL defaults to `http://127.0.0.1:8000` if the variable is not configured.

## Development

```bash
npm run dev
```

Open `http://localhost:5173`.

## Available Commands

| Command | Purpose |
|---|---|
| `npm run dev` | Start development server |
| `npm test -- --run` | Run tests |
| `npm run build` | Create production build |
| `npx tsc --noEmit` | Check TypeScript types |

Production files are generated in `dist/`.

## Current Features

- React + TypeScript dashboard.
- WebRTC connection to the Python backend.
- Canvas-based video rendering using a hidden video decoder.
- Start and Reset controls.
- Connection status display.
- Keyboard action capture and sequence counter.
- Keyboard control legend.
- DataChannel ping/pong latency measurement.
- Video frame draw counter.
- Video FPS measurement using `requestVideoFrameCallback` with a timer fallback.
- Performance overlay showing FPS, latency, connection state, current action, and frame count.
- Stage error boundary with a retry button.
- Action transmission over the actions DataChannel with server acknowledgements.
- Acknowledgement latency, averaged over the last 20 acks.

## Keyboard Controls

| Key | Action |
|---|---|
| W / Arrow Up | MOVE_FORWARD |
| S / Arrow Down | MOVE_BACKWARD |
| A / Arrow Left | TURN_LEFT |
| D / Arrow Right | TURN_RIGHT |
| E | PICK_OBJECT |
| Escape | STOP |
| R | RESET |

Repeated keydown events are ignored. Keyboard events originating from input, textarea, and content-editable elements are ignored.

## WebRTC Connection Flow

1. Frontend requests backend configuration from `/api/config`.
2. Creates a WebRTC peer connection and a receive-only video transceiver.
3. Creates the `actions` DataChannel.
4. Creates an SDP offer and waits for ICE gathering.
5. Sends the offer to `/offer`.
6. Applies the backend SDP answer.
7. Receives the video stream and renders it on the canvas.

## Backend Configuration

The current Week 1 contract specifies:

| Setting | Value |
|---|---|
| Backend | `127.0.0.1:8000` |
| Frontend | `localhost:5173` |
| Signaling endpoint | `POST /offer` |
| Configuration endpoint | `GET /api/config` |
| DataChannel | `actions` |
| Dummy video | 640x480 at 10 FPS |

## Current Limitations

- Designed for local development.
- No TURN server configured.
- No automatic reconnection.
- Keyboard actions and Reset are sent over the actions DataChannel, and the server acknowledges each one.
- Displayed latency is the acknowledgement round-trip; ping/pong is the fallback until the first ack.
- The backend streams a 640x480 dummy video at 10 FPS; the real world model is not connected yet.
- FPS is sampled once per second and shown as a rounded value; the overlay shows `—` until the stream is active.

---

**Project:** WorldForge
**Development phase:** Week 1 - Frontend WebRTC & UI
