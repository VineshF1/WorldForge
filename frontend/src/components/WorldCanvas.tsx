import { useEffect, useRef } from 'react'

interface WorldCanvasProps {
  stream: MediaStream | null
  latency: number | null
}

function WorldCanvas({ stream, latency }: WorldCanvasProps) {
  const videoRef = useRef<HTMLVideoElement>(null)

  useEffect(() => {
    const video = videoRef.current
    if (!video) return

    video.srcObject = stream

    return () => {
      video.srcObject = null
    }
  }, [stream])

  return (
    <section className="stage" aria-label="World simulation canvas">
      <div className="stage-frame">
        {stream ? (
          <video
            ref={videoRef}
            className="stage-video"
            autoPlay
            playsInline
            muted
            aria-label="Live world simulation"
          />
        ) : (
          <p className="stage-placeholder">Waiting for stream</p>
        )}

        <div className="stage-overlay">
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

export default WorldCanvas
