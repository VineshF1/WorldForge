
import { formatAction, formatFps, formatMs } from '../utils/format'
import type { ConnectionStatus } from '../hooks/useWebRTC'

interface StatsOverlayProps {
  fps: number | null
  latencyMs: number | null
  connectionState: ConnectionStatus
  currentAction: string
  frameCount: number
}

function StatsOverlay({
  fps,
  latencyMs,
  connectionState,
  currentAction,
  frameCount,
}: StatsOverlayProps) {
  return (
    <aside className="stats-overlay" aria-label="Performance statistics">
      <div className="stats-item">
        <span className="stats-label">FPS</span>
        <span className="stats-value">{formatFps(fps)}</span>
      </div>

      <div className="stats-item">
        <span className="stats-label">Latency</span>
        <span className="stats-value">{formatMs(latencyMs)}</span>
      </div>

      <div className="stats-item">
        <span className="stats-label">Connection</span>
        <span className="stats-value">{connectionState}</span>
      </div>

      <div className="stats-item">
        <span className="stats-label">Action</span>
        <span className="stats-value">{formatAction(currentAction)}</span>
      </div>

      <div className="stats-item">
        <span className="stats-label">Frames</span>
        <span className="stats-value">{frameCount}</span>
      </div>
    </aside>
  )
}

export default StatsOverlay
