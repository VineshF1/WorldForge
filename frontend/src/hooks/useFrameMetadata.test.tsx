import { act, renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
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
})
