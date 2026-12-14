
import { useEffect, useState, type RefObject } from 'react'

interface UseCanvasRendererOptions {
  videoRef: RefObject<HTMLVideoElement | null>
  canvasRef: RefObject<HTMLCanvasElement | null>
  active: boolean
}

export function useCanvasRenderer({
  videoRef,
  canvasRef,
  active,
}: UseCanvasRendererOptions) {
  const [frameCount, setFrameCount] = useState(0)

  useEffect(() => {
    if (!active) return

    let animationFrameId = 0

    const renderFrame = () => {
      const video = videoRef.current
      const canvas = canvasRef.current

      if (video && canvas && video.readyState >= 2) {
        const context = canvas.getContext('2d')

        if (context) {
          const width = video.videoWidth
          const height = video.videoHeight

          if (width > 0 && height > 0) {
            if (canvas.width !== width || canvas.height !== height) {
              canvas.width = width
              canvas.height = height
            }

            context.drawImage(video, 0, 0, width, height)
            setFrameCount((count) => count + 1)
          }
        }
      }

      animationFrameId = requestAnimationFrame(renderFrame)
    }

    animationFrameId = requestAnimationFrame(renderFrame)

    return () => {
      cancelAnimationFrame(animationFrameId)
    }
  }, [videoRef, canvasRef, active])

  return { frameCount }
}
