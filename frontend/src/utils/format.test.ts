
import { describe, expect, it } from 'vitest'
import { formatAction, formatFps, formatMs } from './format'

describe('formatFps', () => {
  it('returns a placeholder for null', () => {
    expect(formatFps(null)).toBe('—')
  })

  it('formats zero correctly', () => {
    expect(formatFps(0)).toBe('0 FPS')
  })

  it('rounds FPS values', () => {
    expect(formatFps(29.6)).toBe('30 FPS')
    expect(formatFps(29.4)).toBe('29 FPS')
  })
})

describe('formatMs', () => {
  it('returns a placeholder for null', () => {
    expect(formatMs(null)).toBe('—')
  })

  it('formats zero correctly', () => {
    expect(formatMs(0)).toBe('0 ms')
  })

  it('rounds latency values', () => {
    expect(formatMs(12.6)).toBe('13 ms')
    expect(formatMs(12.4)).toBe('12 ms')
  })
})

describe('formatAction', () => {
  it('returns a placeholder for null and NONE', () => {
    expect(formatAction(null)).toBe('—')
    expect(formatAction('NONE')).toBe('—')
  })

  it('replaces underscores with spaces', () => {
    expect(formatAction('MOVE_FORWARD')).toBe('MOVE FORWARD')
    expect(formatAction('PICK_OBJECT')).toBe('PICK OBJECT')
    expect(formatAction('TURN_LEFT')).toBe('TURN LEFT')
  })
})
