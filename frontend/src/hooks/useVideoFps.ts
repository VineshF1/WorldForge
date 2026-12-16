
import { useEffect, useState, type RefObject } from 'react'

export function useVideoFps(
  videoRef: RefObject<HTMLVideoElement | null>,
  active: boolean,
): number | null {
  const [fps, setFps] = useState<number | null>(null)

  useEffect(() => {
    const video = videoRef.current

    if (!video || !active) {
      setFps(null)
      return
    }

    let frameCount = 0
    let stopped = false
    let callbackId: number | undefined
    let animationFrameId: number | undefined

    const updateFps = () => {
      if (stopped) return

      setFps(frameCount)
      frameCount = 0
    }

    const intervalId = setInterval(updateFps, 1000)

    if (typeof video.requestVideoFrameCallback === 'function') {
      const onFrame = () => {
        if (stopped) return

        frameCount += 1
        callbackId = video.requestVideoFrameCallback(onFrame)
      }

      callbackId = video.requestVideoFrameCallback(onFrame)
    } else {
      let lastVideoTime = -1

      const sampleFrame = () => {
        if (stopped) return

        if (
          video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
          video.currentTime !== lastVideoTime
        ) {
          frameCount += 1
          lastVideoTime = video.currentTime
        }

        animationFrameId = requestAnimationFrame(sampleFrame)
      }

      animationFrameId = requestAnimationFrame(sampleFrame)
    }

    return () => {
      stopped = true
      clearInterval(intervalId)

      if (callbackId !== undefined) {
        video.cancelVideoFrameCallback(callbackId)
      }

      if (animationFrameId !== undefined) {
        cancelAnimationFrame(animationFrameId)
      }
    }
  }, [videoRef, active])

  return fps
}
