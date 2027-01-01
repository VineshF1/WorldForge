import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useVideoFps } from './useVideoFps'

describe('useVideoFps', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('reports received video frames rather than a configured target FPS', () => {
    let callback: FrameRequestCallback | null = null
    const video = {
      requestVideoFrameCallback: vi.fn((next: FrameRequestCallback) => {
        callback = next
        return 1
      }),
      cancelVideoFrameCallback: vi.fn(),
    } as unknown as HTMLVideoElement
    const videoRef = { current: video }

    const { result } = renderHook(() => useVideoFps(videoRef, true))

    act(() => {
      callback?.(0)
      callback?.(0)
      callback?.(0)
      vi.advanceTimersByTime(1000)
    })

    expect(result.current).toBe(3)
  })

  it('does not retain a previous FPS after becoming inactive', () => {
    const video = {
      requestVideoFrameCallback: vi.fn(() => 1),
      cancelVideoFrameCallback: vi.fn(),
    } as unknown as HTMLVideoElement
    const videoRef = { current: video }
    const { result, rerender } = renderHook(
      ({ active }) => useVideoFps(videoRef, active),
      { initialProps: { active: true } },
    )

    rerender({ active: false })

    expect(result.current).toBeNull()
  })
})
