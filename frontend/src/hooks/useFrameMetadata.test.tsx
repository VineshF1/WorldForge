import { act, renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { useFrameMetadata } from './useFrameMetadata'

class MockDataChannel extends EventTarget {
  readyState: RTCDataChannelState = 'open'
}

function frameMessage(overrides: Record<string, unknown> = {}) {
  return JSON.stringify({
    type: 'frame',
    frame_index: 7,
    action: 'TURN_RIGHT',
    generated: {
      label: 'generated (DiT hole refinement; unobserved regions synthesized, not ground truth)',
      filled: true,
      reason: 'refined',
      pixel_fraction: 0.25,
      latent_fraction: 0.3,
      detail: null,
    },
    ...overrides,
  })
}

const telemetryCases: Array<{
  name: string
  fields: Record<string, unknown>
  expectedSteps: number | undefined
  expectedRefineMs: number | null | undefined
  expectedElapsedMs: number | null | undefined
}> = [
  {
    name: 'absent telemetry',
    fields: {},
    expectedSteps: undefined,
    expectedRefineMs: undefined,
    expectedElapsedMs: undefined,
  },
  {
    name: 'valid telemetry',
    fields: { num_inference_steps: 4, refine_ms: 123.5, elapsed_ms: 42.5 },
    expectedSteps: 4,
    expectedRefineMs: 123.5,
    expectedElapsedMs: 42.5,
  },
  {
    name: 'refinement duration without a step count',
    fields: { refine_ms: 123.5, elapsed_ms: 42.5 },
    expectedSteps: undefined,
    expectedRefineMs: 123.5,
    expectedElapsedMs: 42.5,
  },
  {
    name: 'a null refinement duration',
    fields: { num_inference_steps: 2, refine_ms: null, elapsed_ms: null },
    expectedSteps: 2,
    expectedRefineMs: null,
    expectedElapsedMs: null,
  },
  {
    name: 'malformed telemetry',
    fields: {
      num_inference_steps: -1,
      refine_ms: 'unknown',
      elapsed_ms: '42.5',
    },
    expectedSteps: undefined,
    expectedRefineMs: undefined,
    expectedElapsedMs: undefined,
  },
]

describe('useFrameMetadata', () => {
  it('keeps the latest generated-region metadata from the channel', () => {
    const channel = new MockDataChannel()

    const { result } = renderHook(() =>
      useFrameMetadata(channel as unknown as RTCDataChannel),
    )

    expect(result.current).toBeNull()

    act(() => {
      channel.dispatchEvent(
        new MessageEvent('message', { data: frameMessage() }),
      )
    })

    expect(result.current?.generated.reason).toBe('refined')
    expect(result.current?.generated.pixel_fraction).toBe(0.25)

    act(() => {
      channel.dispatchEvent(
        new MessageEvent('message', {
          data: frameMessage({
            frame_index: 8,
            generated: {
              label: 'unobserved renderer region (refinement pending; observed geometry shown)',
              filled: false,
              reason: 'refining',
              pixel_fraction: 0.19,
              latent_fraction: 0.2,
              detail: null,
            },
          }),
        }),
      )
    })

    expect(result.current?.frame_index).toBe(8)
    expect(result.current?.generated.reason).toBe('refining')
  })

  it('ignores non-frame DataChannel messages', () => {
    const channel = new MockDataChannel()

    const { result } = renderHook(() =>
      useFrameMetadata(channel as unknown as RTCDataChannel),
    )

    act(() => {
      channel.dispatchEvent(
        new MessageEvent('message', {
          data: JSON.stringify({
            type: 'ack',
            seq: 1,
            server_t: 1,
            accepted: true,
          }),
        }),
      )
      channel.dispatchEvent(
        new MessageEvent('message', {
          data: JSON.stringify({ type: 'pong', t: 1, server_t: 2 }),
        }),
      )
    })

    expect(result.current).toBeNull()
  })

  it.each(telemetryCases)(
    'preserves generated metadata with $name',
    ({ fields, expectedSteps, expectedRefineMs, expectedElapsedMs }) => {
      const channel = new MockDataChannel()
      const { result } = renderHook(() =>
        useFrameMetadata(channel as unknown as RTCDataChannel),
      )

      act(() => {
        channel.dispatchEvent(
          new MessageEvent('message', {
            data: frameMessage(fields),
          }),
        )
      })

      expect(result.current?.num_inference_steps).toBe(expectedSteps)
      expect(result.current?.refine_ms).toBe(expectedRefineMs)
      expect(result.current?.elapsed_ms).toBe(expectedElapsedMs)
      expect(result.current?.generated.reason).toBe('refined')
      expect(result.current?.generated.filled).toBe(true)
      expect(result.current?.generated.pixel_fraction).toBe(0.25)
      expect(result.current?.generated.label).toContain('not ground truth')
    },
  )

  it.each([
    {
      name: 'a valid sampler',
      fields: { sampler: 'consistency', num_inference_steps: 3, refine_ms: 56 },
      expectedSampler: 'consistency',
      expectedSteps: 3,
      expectedRefineMs: 56,
    },
    {
      name: 'an absent sampler',
      fields: {},
      expectedSampler: undefined,
      expectedSteps: undefined,
      expectedRefineMs: undefined,
    },
    {
      name: 'a malformed sampler',
      fields: { sampler: 42, num_inference_steps: 3, refine_ms: 56 },
      expectedSampler: undefined,
      expectedSteps: 3,
      expectedRefineMs: 56,
    },
  ])(
    'keeps generated metadata and telemetry with $name',
    ({ fields, expectedSampler, expectedSteps, expectedRefineMs }) => {
      const channel = new MockDataChannel()
      const { result } = renderHook(() =>
        useFrameMetadata(channel as unknown as RTCDataChannel),
      )

      act(() => {
        channel.dispatchEvent(
          new MessageEvent('message', { data: frameMessage(fields) }),
        )
      })

      expect(result.current?.sampler).toBe(expectedSampler)
      expect(result.current?.num_inference_steps).toBe(expectedSteps)
      expect(result.current?.refine_ms).toBe(expectedRefineMs)
      expect(result.current?.generated.reason).toBe('refined')
      expect(result.current?.generated.filled).toBe(true)
      expect(result.current?.generated.pixel_fraction).toBe(0.25)
      expect(result.current?.generated.label).toContain('not ground truth')
    },
  )

  it('drops metadata when the channel disconnects or is replaced', () => {
    const first = new MockDataChannel()

    const { result, rerender } = renderHook(
      ({ channel }: { channel: RTCDataChannel | null }) =>
        useFrameMetadata(channel),
      {
        initialProps: {
          channel: first as unknown as RTCDataChannel | null,
        },
      },
    )

    act(() => {
      first.dispatchEvent(
        new MessageEvent('message', { data: frameMessage() }),
      )
    })

    expect(result.current).not.toBeNull()

    rerender({ channel: null })
    expect(result.current).toBeNull()

    const second = new MockDataChannel()
    rerender({ channel: second as unknown as RTCDataChannel })
    expect(result.current).toBeNull()
  })

  it('removes the old listener and ignores late messages from the old channel', () => {
    const oldChannel = new MockDataChannel()
    const currentChannel = new MockDataChannel()
    const removeListener = vi.spyOn(oldChannel, 'removeEventListener')

    const { result, rerender } = renderHook(
      ({ channel }: { channel: RTCDataChannel }) => useFrameMetadata(channel),
      {
        initialProps: {
          channel: oldChannel as unknown as RTCDataChannel,
        },
      },
    )

    act(() => {
      oldChannel.dispatchEvent(
        new MessageEvent('message', {
          data: frameMessage({ frame_index: 10 }),
        }),
      )
    })
    expect(result.current?.frame_index).toBe(10)

    rerender({ channel: currentChannel as unknown as RTCDataChannel })
    expect(removeListener).toHaveBeenCalledTimes(1)
    expect(removeListener).toHaveBeenCalledWith('message', expect.any(Function))
    expect(result.current).toBeNull()

    act(() => {
      currentChannel.dispatchEvent(
        new MessageEvent('message', {
          data: frameMessage({ frame_index: 11 }),
        }),
      )
    })
    expect(result.current?.frame_index).toBe(11)

    act(() => {
      oldChannel.dispatchEvent(
        new MessageEvent('message', {
          data: frameMessage({ frame_index: 99 }),
        }),
      )
    })

    expect(result.current?.frame_index).toBe(11)
    expect(result.current?.generated.label).toContain('not ground truth')
  })
})
