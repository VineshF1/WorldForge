# WorldForge Frontend

The frontend for **WorldForge — Action-Conditioned World Model**, an interactive interface for the WorldForge simulation.

## Requirements

- Node.js
- npm
- Python backend (for future signaling and simulation integration)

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

See `.env.example` for the template.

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
- 16:9 simulation viewport placeholder
- Keyboard action handling
- Current action and sequence display
- Simulation connection status
- FPS and latency status placeholders

## Keyboard Controls

| Key | Action |
|---|---|
| W / Arrow Up | MOVE_FORWARD |
| S / Arrow Down | MOVE_BACKWARD |
| A / Arrow Left | TURN_LEFT |
| D / Arrow Right | TURN_RIGHT |
| Q | PICK_OBJECT |
| Escape | STOP |
| R | RESET |

## Current Development Status

The simulation viewport currently displays a placeholder. WebRTC signaling and live simulation streaming are not yet implemented in this frontend.

---

**Project:** WorldForge
**Development phase:** Week 1