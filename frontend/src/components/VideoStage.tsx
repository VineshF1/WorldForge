
import { useEffect, useRef } from 'react'
import { useCanvasRenderer } from '../hooks/useCanvasRenderer'
import type { ConnectionStatus } from '../hooks/useWebRTC'

interface VideoStageProps {
  stream: MediaStream | null
  connectionStatus: ConnectionStatus
  dataChannel: RTCDataChannel | null
  latency: number | null
  error: string | null
  seq: number
  connect: () => Promise<void>
  disconnect: () => void
  onReset: () => void
}

function VideoStage({
  stream,
  connectionStatus,
  dataChannel,
  latency,
  error,
  seq,
  connect,
  disconnect,
  onReset,
}: VideoStageProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  const { frameCount } = useCanvasRenderer({
    videoRef,
    canvasRef,
    active: connectionStatus === 'connected' && stream !== null,
  })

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
    if (dataChannel?.readyState === 'open') {
      dataChannel.send(JSON.stringify({
        type: 'action',
        action: 'RESET',
        seq: seq + 1,
        t: performance.now(),
      }))
    }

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

        <div className="stage-overlay">
          <span className="metric">
            <span>frames</span>
            <span className="metric-value">{frameCount}</span>
          </span>

          <span className="metric">
            <span>fps</span>
            <span className="metric-value">--</span>
          </span>

          <span className="metric">
            <span>latency</span>
            <span className="metric-value">
              {latency === null ? '--' : `${latency} ms`}
            </span>
          </span>
        </div>
      </div>
    </section>
  )
}

export default VideoStage
