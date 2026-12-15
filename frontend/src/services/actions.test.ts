
import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  getSentActionTime,
  parseAck,
  removeSentActionTime,
  sendAction,
} from './actions'

describe('actions service', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('sends the exact action message when the channel is open', () => {
    vi.spyOn(performance, 'now').mockReturnValue(1234.5)

    const channel = {
      readyState: 'open',
      send: vi.fn(),
    } as unknown as RTCDataChannel

    expect(sendAction(channel, 'MOVE_FORWARD', 1)).toBe(true)

    expect(channel.send).toHaveBeenCalledWith(
      JSON.stringify({
        type: 'action',
        action: 'MOVE_FORWARD',
        seq: 1,
        t: 1234.5,
      }),
    )

    expect(getSentActionTime(1)).toBe(1234.5)
    removeSentActionTime(1)
  })

  it('returns false when the channel is missing', () => {
    expect(sendAction(null, 'MOVE_FORWARD', 2)).toBe(false)
  })

  it('returns false when the channel is not open', () => {
    const channel = {
      readyState: 'connecting',
      send: vi.fn(),
    } as unknown as RTCDataChannel

    expect(sendAction(channel, 'MOVE_FORWARD', 3)).toBe(false)
    expect(channel.send).not.toHaveBeenCalled()
  })

  it('returns false if sending throws', () => {
    const channel = {
      readyState: 'open',
      send: vi.fn(() => {
        throw new Error('Channel send failed')
      }),
    } as unknown as RTCDataChannel

    expect(sendAction(channel, 'MOVE_FORWARD', 4)).toBe(false)
    expect(getSentActionTime(4)).toBeUndefined()
  })

  it('parses a valid accepted acknowledgement', () => {
    const ack = parseAck(
      JSON.stringify({
        type: 'ack',
        seq: 1,
        server_t: 1730000000010,
        accepted: true,
      }),
    )

    expect(ack).toEqual({
      type: 'ack',
      seq: 1,
      server_t: 1730000000010,
      accepted: true,
    })
  })

  it('parses a rejected acknowledgement with an error', () => {
    const ack = parseAck({
      type: 'ack',
      seq: 2,
      server_t: 1730000000010,
      accepted: false,
      error: 'Invalid action',
    })

    expect(ack?.accepted).toBe(false)
    expect(ack?.error).toBe('Invalid action')
  })

  it('rejects invalid acknowledgement messages', () => {
    expect(parseAck('invalid JSON')).toBeNull()
    expect(parseAck(null)).toBeNull()
    expect(parseAck({ type: 'pong' })).toBeNull()
    expect(
      parseAck({
        type: 'ack',
        seq: '1',
        server_t: 123,
        accepted: true,
      }),
    ).toBeNull()
  })

  it('removes a tracked timestamp', () => {
    vi.spyOn(performance, 'now').mockReturnValue(500)

    const channel = {
      readyState: 'open',
      send: vi.fn(),
    } as unknown as RTCDataChannel

    sendAction(channel, 'STOP', 5)
    removeSentActionTime(5)

    expect(getSentActionTime(5)).toBeUndefined()
  })
})
