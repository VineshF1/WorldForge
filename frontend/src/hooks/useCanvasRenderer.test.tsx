
import { renderHook, act } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useCanvasRenderer } from './useCanvasRenderer'

describe('useCanvasRenderer', () => {
  let drawImage: ReturnType<typeof vi.fn>
  let animationFrameCallback: FrameRequestCallback | null
  let requestAnimationFrameSpy: ReturnType<typeof vi.spyOn>
  let cancelAnimationFrameSpy: ReturnType<typeof vi.spyOn>

  beforeEach(() => {
    drawImage = vi.fn()
    animationFrameCallback = null

    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      drawImage,
    } as unknown as CanvasRenderingContext2D)

    requestAnimationFrameSpy = vi
      .spyOn(window, 'requestAnimationFrame')
      .mockImplementation((callback) => {
        animationFrameCallback = callback
        return 1
      })

    cancelAnimationFrameSpy = vi
      .spyOn(window, 'cancelAnimationFrame')
      .mockImplementation(() => {})
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('draws a frame when the video is ready', () => {
    const video = document.createElement('video')
    const canvas = document.createElement('canvas')

    Object.defineProperties(video, {
      readyState: { configurable: true, value: 2 },
      videoWidth: { configurable: true, value: 640 },
      videoHeight: { configurable: true, value: 360 },
    })

    const { result, unmount } = renderHook(() =>
      useCanvasRenderer({
        videoRef: { current: video },
        canvasRef: { current: canvas },
        active: true,
      }),
    )

    act(() => {
      animationFrameCallback?.(0)
    })

    expect(drawImage).toHaveBeenCalledWith(video, 0, 0, 640, 360)
    expect(canvas.width).toBe(640)
    expect(canvas.height).toBe(360)
    expect(result.current.frameCount).toBe(1)

    unmount()
  })

  it('does not draw when the video is not ready', () => {
    const video = document.createElement('video')
    const canvas = document.createElement('canvas')

    Object.defineProperty(video, 'readyState', {
      configurable: true,
      value: 1,
    })

    const { result, unmount } = renderHook(() =>
      useCanvasRenderer({
        videoRef: { current: video },
        canvasRef: { current: canvas },
        active: true,
      }),
    )

    act(() => {
      animationFrameCallback?.(0)
    })

    expect(drawImage).not.toHaveBeenCalled()
    expect(result.current.frameCount).toBe(0)

    unmount()
  })

  it('does not start rendering when inactive', () => {
    const video = document.createElement('video')
    const canvas = document.createElement('canvas')

    renderHook(() =>
      useCanvasRenderer({
        videoRef: { current: video },
        canvasRef: { current: canvas },
        active: false,
      }),
    )

    expect(requestAnimationFrameSpy).not.toHaveBeenCalled()
  })

  it('cancels the animation frame when unmounted', () => {
    const video = document.createElement('video')
    const canvas = document.createElement('canvas')

    const { unmount } = renderHook(() =>
      useCanvasRenderer({
        videoRef: { current: video },
        canvasRef: { current: canvas },
        active: true,
      }),
    )

    unmount()

    expect(cancelAnimationFrameSpy).toHaveBeenCalledWith(1)
  })
})
