
import {
  formatAction,
  formatActionAckLatency,
  formatElapsedTime,
  formatFps,
  formatInferenceSteps,
  formatRefineLatency,
  formatSampler,
} from '../utils/format'
import type { ConnectionStatus } from '../hooks/useWebRTC'

interface StatsOverlayProps {
  fps: number | null
  latencyMs: number | null
  refineMs?: number | null
  elapsedMs?: number | null
  numInferenceSteps?: number | null
  sampler?: string | null
  connectionState: ConnectionStatus
  currentAction: string
  frameCount: number
}

function StatsOverlay({
  fps,
  latencyMs,
  refineMs = null,
  elapsedMs = null,
  numInferenceSteps = null,
  sampler = null,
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
        <span className="stats-label">Action ack</span>
        <span className="stats-value">{formatActionAckLatency(latencyMs)}</span>
      </div>

      <div className="stats-item">
        <span className="stats-label">Refine</span>
        <span className="stats-value">{formatRefineLatency(refineMs)}</span>
      </div>

      <div className="stats-item">
        <span className="stats-label">Elapsed</span>
        <span className="stats-value">{formatElapsedTime(elapsedMs)}</span>
      </div>

      <div className="stats-item">
        <span className="stats-label">Steps</span>
        <span className="stats-value">{formatInferenceSteps(numInferenceSteps)}</span>
      </div>

      <div className="stats-item">
        <span className="stats-label">Sampler</span>
        <span className="stats-value">{formatSampler(sampler)}</span>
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
