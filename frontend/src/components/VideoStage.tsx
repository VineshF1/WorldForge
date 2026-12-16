
import { useEffect, useRef } from 'react'
import { useCanvasRenderer } from '../hooks/useCanvasRenderer'
import { useVideoFps } from '../hooks/useVideoFps'
import type { ConnectionStatus } from '../hooks/useWebRTC'
import StatsOverlay from './StatsOverlay'

interface VideoStageProps {
  stream: MediaStream | null
  connectionStatus: ConnectionStatus
  latency: number | null
  error: string | null
  currentAction: string
  connect: () => Promise<void>
  disconnect: () => void
  onReset: () => void
}

function VideoStage({
  stream,
  connectionStatus,
  latency,
  error,
  currentAction,
  connect,
  disconnect,
  onReset,
}: VideoStageProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  const active = connectionStatus === 'connected' && stream !== null

  const { frameCount } = useCanvasRenderer({
    videoRef,
    canvasRef,
    active,
  })

  const fps = useVideoFps(videoRef, active)

  useEffect(() => {
    const video = videoRef.current
    if (!video) return

    video.srcObject = stream

    if (stream) {
      const playResult = video.play()

      if (playResult instanceof Promise) {
        void playResult.catch(() => {
          // The video can start when the browser permits playback.
        })
      }
    }

    return () => {
      video.srcObject = null
    }
  }, [stream])

  const handleReset = () => {
    onReset()
    disconnect()
  }

  const waiting = connectionStatus !== 'connected' || !stream

  return (
    <section className="stage" aria-label="World simulation canvas">
      <div className="stage-frame">
        <video
          ref={videoRef}
          className="stage-video-hidden"
          autoPlay
          playsInline
          muted
          aria-hidden="true"
        />

        <canvas
          ref={canvasRef}
          className="stage-canvas"
          aria-label="Live world simulation"
        />

        {waiting && (
          <div className="stage-controls">
            <p className="stage-placeholder">
              {connectionStatus === 'connecting'
                ? 'Connecting to backend...'
                : 'Waiting for stream'}
            </p>

            <button
              type="button"
              onClick={() => void connect()}
              disabled={connectionStatus === 'connecting'}
            >
              Start
            </button>
          </div>
        )}

        {error && (
          <p className="stage-error" role="alert">
            Connection error: {error}
          </p>
        )}

        <button
          type="button"
          className="stage-reset"
          onClick={handleReset}
          disabled={connectionStatus === 'disconnected'}
        >
          Reset
        </button>

        <StatsOverlay
          fps={fps}
          latencyMs={latency}
          connectionState={connectionStatus}
          currentAction={currentAction}
          frameCount={frameCount}
        />
      </div>
    </section>
  )
}

export default VideoStage
