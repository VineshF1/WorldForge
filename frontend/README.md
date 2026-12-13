# WorldForge Frontend

The frontend for **WorldForge - Action-Conditioned Generative World Model Simulator**, an interactive interface for the WorldForge simulation.

## Requirements

- Node.js 20.19+ or 22.12+
- npm
- Python backend for the WebRTC signaling server

## Installation

From the `frontend/` directory, install dependencies:

```bash
npm install
```

## Environment Configuration

Create a `.env` file in the `frontend/` directory.

Configure the signaling server URL:

```env
VITE_SIGNALING_URL=http://127.0.0.1:8000
```

See `.env.example` for the template. The signaling client is not wired into the dashboard yet, so nothing reads this variable today; it is reserved for the connection work and matches the backend port contract.

## Development

Start the Vite development server:

```bash
npm run dev
```

The frontend is available at:

`http://localhost:5173`

## Testing

Run the frontend test suite:

```bash
npm test -- --run
```

## Production Build

Create a production build:

```bash
npm run build
```

The generated files are placed in `dist/`.

## TypeScript Validation

Check the TypeScript code for errors:

```bash
npx tsc --noEmit
```

## Current Features

- WorldForge simulation dashboard
- Full-height simulation viewport placeholder
- Keyboard action handling
- Current action readout and sequence counter
- Stream status group
- Connection lamp and fps/latency placeholders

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

## Current Development Status

The viewport still shows a placeholder. The backend accepts `POST /offer` and streams a 640x480 dummy video track at 10 FPS, but the dashboard does not attach to it yet: the connection lamp stays `disconnected` and the stream row reads `waiting` until the WebRTC client lands.

---

**Project:** WorldForge
**Development phase:** Week 1