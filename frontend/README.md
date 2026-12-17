# WorldForge Frontend

The React + TypeScript frontend for **WorldForge - Action-Conditioned Generative World Model Simulator**.

## Requirements

- Node.js 20.19+ or 22.12+
- npm
- Python backend for WebRTC signaling and video streaming

## Installation

From the `frontend/` directory:

```bash
npm ci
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
| `npm ci` | Install dependencies from the lockfile |
| `npm run dev` | Start development server |
| `npm test -- --run` | Run tests |
| `npm run build` | Create production build |
| `npx tsc --noEmit` | Check TypeScript types |

Production files are generated in `dist/`.

## Architecture

The frontend is organized around three main flows:

### 1. Application and WebRTC connection

```text
App
 â””â”€â”€ useWebRTC
      â””â”€â”€ services/signaling.ts
```

The application uses `useWebRTC` to manage the WebRTC connection. The signaling service communicates with the Python backend to exchange the SDP offer and answer.

### 2. Keyboard actions and DataChannel

```text
useKeyboardActions
 â””â”€â”€ useActionChannel
      â””â”€â”€ DataChannel
```

Keyboard input is converted into WorldForge actions and transmitted through the actions DataChannel. The backend acknowledges received actions.

### 3. Video rendering

```text
VideoStage
 â””â”€â”€ useCanvasRenderer
      â””â”€â”€ Canvas
```

The video stream is received through WebRTC and rendered onto a canvas.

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
- Acknowledgement latency, averaged over the last 20 acknowledgements.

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

| Setting | Value |
|---|---|
| Backend | `127.0.0.1:8000` |
| Frontend | `localhost:5173` |
| Signaling endpoint | `POST /offer` |
| Configuration endpoint | `GET /api/config` |
| DataChannel | `actions` |
| Dummy video | 640x480 at 10 FPS |

## Manual Verification

Run the backend from the repository root:

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In a separate terminal, start the frontend:

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173` in the browser.

Verify the following:

1. The frontend page loads successfully.
2. Click **Start** and confirm that the WebRTC connection is established.
3. Confirm that the dummy video stream appears on the canvas.
4. Check that the performance overlay displays connection status, FPS, latency, and frame count.
5. Press the keyboard controls and confirm that actions are transmitted.
6. Confirm that the action sequence counter and acknowledgements update.
7. Click **Reset** and verify that the reset action is acknowledged.

The Week 1 UI screenshot is available at `docs/frontend/week1_ui.png`.

## Current Limitations

- Designed for local development.
- No TURN server configured.
- No automatic reconnection.
- Keyboard actions and Reset are sent over the actions DataChannel, and the server acknowledges each one.
- Displayed latency is the acknowledgement round-trip; ping/pong is the fallback until the first acknowledgement.
- The backend streams a 640x480 dummy video at 10 FPS; the real world model is not connected yet.
- FPS is sampled once per second and shown as a rounded value; the overlay shows `—` until the stream is active.

---

**Project:** WorldForge
**Development phase:** Week 1 - Frontend WebRTC & UI
