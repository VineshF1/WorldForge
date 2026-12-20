import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { useActionChannel } from './useActionChannel'
import { useKeyboardActions } from './useKeyboardActions'

class MockDataChannel extends EventTarget {
  readyState: RTCDataChannelState = 'open'
  send = vi.fn()
}

describe('useActionChannel', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('sends a keyboard action when the channel is open', () => {
    vi.spyOn(performance, 'now').mockReturnValue(100)

    const channel = new MockDataChannel()

    renderHook(() =>
      useActionChannel(
        channel as unknown as RTCDataChannel,
        1,
        'MOVE_FORWARD',
      ),
    )

    expect(channel.send).toHaveBeenCalledOnce()

    expect(JSON.parse(channel.send.mock.calls[0][0])).toEqual({
      type: 'action',
      action: 'MOVE_FORWARD',
      seq: 1,
      t: 100,
    })
  })

  it('sends a pending action when the channel opens', () => {
    vi.spyOn(performance, 'now').mockReturnValue(200)

    const channel = new MockDataChannel()
    channel.readyState = 'connecting'

    renderHook(() =>
      useActionChannel(
        channel as unknown as RTCDataChannel,
        1,
        'TURN_LEFT',
      ),
    )

    expect(channel.send).not.toHaveBeenCalled()

    act(() => {
      channel.readyState = 'open'
      channel.dispatchEvent(new Event('open'))
    })

    expect(channel.send).toHaveBeenCalledOnce()
    expect(JSON.parse(channel.send.mock.calls[0][0]).action).toBe('TURN_LEFT')
  })

  it('sends the first action after the channel reconnects', () => {
    vi.spyOn(performance, 'now').mockReturnValue(300)

    const firstChannel = new MockDataChannel()

    const { rerender } = renderHook(
      ({ channel, seq, action }) =>
        useActionChannel(
          channel as unknown as RTCDataChannel,
          seq,
          action,
        ),
      {
        initialProps: {
          channel: firstChannel,
          seq: 1,
          action: 'MOVE_FORWARD' as const,
        },
      },
    )

    expect(firstChannel.send).toHaveBeenCalledOnce()

    const secondChannel = new MockDataChannel()

    rerender({
      channel: secondChannel,
      seq: 1,
      action: 'MOVE_FORWARD',
    })

    expect(secondChannel.send).toHaveBeenCalledOnce()

    expect(JSON.parse(secondChannel.send.mock.calls[0][0])).toMatchObject({
      type: 'action',
      action: 'MOVE_FORWARD',
      seq: 1,
    })
  })

  it('updates acknowledgement latency and average latency', () => {
    const now = vi.spyOn(performance, 'now')
    now.mockReturnValue(100)

    const channel = new MockDataChannel()

    const { result } = renderHook(() =>
      useActionChannel(
        channel as unknown as RTCDataChannel,
        1,
        'MOVE_FORWARD',
      ),
    )

    now.mockReturnValue(145)

    act(() => {
      channel.dispatchEvent(
        new MessageEvent('message', {
          data: JSON.stringify({
            type: 'ack',
            seq: 1,
            server_t: 1730000000010,
            accepted: true,
          }),
        }),
      )
    })

    expect(result.current.lastAck).toEqual({
      seq: 1,
      accepted: true,
      latency: 45,
    })

    expect(result.current.avgLatency).toBe(45)
  })

  it('ignores acknowledgements with unknown sequence numbers', () => {
    vi.spyOn(performance, 'now').mockReturnValue(100)

    const channel = new MockDataChannel()

    const { result } = renderHook(() =>
      useActionChannel(
        channel as unknown as RTCDataChannel,
        1,
        'MOVE_FORWARD',
      ),
    )

    act(() => {
      channel.dispatchEvent(
        new MessageEvent('message', {
          data: JSON.stringify({
            type: 'ack',
            seq: 999,
            server_t: 1730000000010,
            accepted: true,
          }),
        }),
      )
    })

    expect(result.current.lastAck).toBeNull()
    expect(result.current.avgLatency).toBeNull()
  })

  it('calculates the rolling average from the latest acknowledgements', () => {
    const now = vi.spyOn(performance, 'now')
    const channel = new MockDataChannel()

    let currentTime = 0
    now.mockImplementation(() => currentTime)

    const { result, rerender } = renderHook(
      ({ seq, action }) =>
        useActionChannel(
          channel as unknown as RTCDataChannel,
          seq,
          action,
        ),
      {
        initialProps: {
          seq: 1,
          action: 'MOVE_FORWARD' as const,
        },
      },
    )

    for (let seq = 1; seq <= 21; seq += 1) {
      if (seq > 1) {
        rerender({ seq, action: 'MOVE_FORWARD' })
      }

      currentTime = seq * 100

      act(() => {
        channel.dispatchEvent(
          new MessageEvent('message', {
            data: JSON.stringify({
              type: 'ack',
              seq,
              server_t: 1730000000010,
              accepted: true,
            }),
          }),
        )
      })
    }

    expect(result.current.avgLatency).toBe(100)
  })

  it('sends keyboard movement and pick actions through the DataChannel', () => {
    const channel = new MockDataChannel()

    const keyActions = [
      { key: 'w', action: 'MOVE_FORWARD' },
      { key: 'ArrowUp', action: 'MOVE_FORWARD' },
      { key: 's', action: 'MOVE_BACKWARD' },
      { key: 'ArrowDown', action: 'MOVE_BACKWARD' },
      { key: 'a', action: 'TURN_LEFT' },
      { key: 'ArrowLeft', action: 'TURN_LEFT' },
      { key: 'd', action: 'TURN_RIGHT' },
      { key: 'ArrowRight', action: 'TURN_RIGHT' },
      { key: 'e', action: 'PICK_OBJECT' },
    ] as const

    const { result } = renderHook(() => {
      const keyboard = useKeyboardActions()

      useActionChannel(
        channel as unknown as RTCDataChannel,
        keyboard.seq,
        keyboard.lastAction,
      )

      return keyboard
    })

    keyActions.forEach(({ key, action }, index) => {
      act(() => {
        window.dispatchEvent(new KeyboardEvent('keydown', { key }))
      })

      expect(result.current.lastAction).toBe(action)
      expect(result.current.seq).toBe(index + 1)

      act(() => {
        window.dispatchEvent(new KeyboardEvent('keyup', { key }))
      })

      expect(result.current.lastAction).toBe('NONE')
    })

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'x' }))
    })

    expect(result.current.lastAction).toBe('NONE')
    expect(result.current.seq).toBe(keyActions.length)
    expect(channel.send).toHaveBeenCalledTimes(keyActions.length)

    const sentMessages = channel.send.mock.calls.map(
      ([message]) => JSON.parse(message),
    )

    expect(
      sentMessages.map(({ type, action, seq }) => ({
        type,
        action,
        seq,
      })),
    ).toEqual(
      keyActions.map(({ action }, index) => ({
        type: 'action',
        action,
        seq: index + 1,
      })),
    )
  })
})
