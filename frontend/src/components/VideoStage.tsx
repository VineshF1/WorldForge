
import { lazy, Suspense, useEffect, useRef } from 'react'
import { useCanvasRenderer } from '../hooks/useCanvasRenderer'
import { useVideoFps } from '../hooks/useVideoFps'
import type { ConnectionStatus } from '../hooks/useWebRTC'
import {
  describeGeneratedRegion,
  formatRefinementMetadata,
} from '../services/frames'
import type { FrameMetadata } from '../services/frames'
import StatsOverlay from './StatsOverlay'

const SceneViewer = lazy(() => import('./SceneViewer'))

interface VideoStageProps {
  stream: MediaStream | null
  connectionStatus: ConnectionStatus
  latency: number | null
  error: string | null
  currentAction: string
  connect: () => Promise<void>
  disconnect: () => void
  onReset: () => void
  sceneId?: string | null
  frameMetadata?: FrameMetadata | null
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
  sceneId,
  frameMetadata = null,
}: VideoStageProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  const active = connectionStatus === 'connected' && stream !== null
  const showScene = !active && Boolean(sceneId)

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
  const generatedNotice = describeGeneratedRegion(frameMetadata)
  const refinementDetail =
    generatedNotice?.state === 'generated'
      ? formatRefinementMetadata({
          num_inference_steps: frameMetadata?.num_inference_steps,
          refine_ms: frameMetadata?.refine_ms,
        })
      : null
  const generatedNoticeDetail =
    generatedNotice && refinementDetail
      ? `${generatedNotice.detail} · ${refinementDetail}`
      : generatedNotice?.detail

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
          style={{ visibility: active ? 'visible' : 'hidden' }}
        />

        {showScene && sceneId && (
          <Suspense
            fallback={
              <p className="stage-placeholder" role="status">
                Loading reconstructed scene...
              </p>
            }
          >
            <SceneViewer sceneId={sceneId} />
          </Suspense>
        )}

        {waiting && (
          <div className="stage-controls">
            {(connectionStatus === 'connecting' || !showScene) && (
              <p className="stage-placeholder">
                {connectionStatus === 'connecting'
                  ? 'Connecting to backend...'
                  : 'Waiting for stream'}
              </p>
            )}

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

        {generatedNotice && (
          <div
            className="generated-label"
            data-testid="generated-label"
            data-state={generatedNotice.state}
            role="status"
          >
            <span className="generated-label-title">
              {generatedNotice.title}
            </span>
            <span className="generated-label-detail">
              {generatedNoticeDetail}
            </span>
          </div>
        )}

        <button
          type="button"
          className="stage-reset"
          onClick={handleReset}
          disabled={connectionStatus === 'disconnected' && !sceneId}
        >
          Reset
        </button>

        <StatsOverlay
          fps={fps}
          latencyMs={latency}
          refineMs={frameMetadata?.refine_ms ?? null}
          elapsedMs={frameMetadata?.elapsed_ms ?? null}
          numInferenceSteps={frameMetadata?.num_inference_steps ?? null}
          sampler={frameMetadata?.sampler ?? null}
          connectionState={connectionStatus}
          currentAction={currentAction}
          frameCount={frameCount}
        />
      </div>
    </section>
  )
}

export default VideoStage
