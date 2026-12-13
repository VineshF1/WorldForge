
import type { Action } from '../hooks/useKeyboardActions'

interface WorldCanvasProps {
  lastAction: Action
  seq: number
}

function WorldCanvas({ lastAction, seq }: WorldCanvasProps) {
  return (
    <section
      className="world-canvas"
      aria-label="World simulation canvas"
    >
      <div className="canvas-stage">
        <div className="canvas-placeholder">
          <p>Waiting for stream</p>
        </div>
      </div>

      <div className="canvas-status">
        <span>Last action: {lastAction}</span>
        <span>Sequence: {seq}</span>
      </div>
    </section>
  )
}

export default WorldCanvas
