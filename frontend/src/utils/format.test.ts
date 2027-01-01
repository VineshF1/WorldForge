
import { describe, expect, it } from 'vitest'
import {
  formatAction,
  formatActionAckLatency,
  formatElapsedTime,
  formatFps,
  formatInferenceSteps,
  formatMs,
  formatRefineLatency,
  formatSampler,
} from './format'

describe('formatFps', () => {
  it('returns a placeholder for null', () => {
    expect(formatFps(null)).toBe('—')
  })

  it('formats zero correctly', () => {
    expect(formatFps(0)).toBe('0 FPS')
  })

  it('does not round FPS values upward', () => {
    expect(formatFps(29.6)).toBe('29 FPS')
    expect(formatFps(29.4)).toBe('29 FPS')
  })

  it('rejects negative and non-finite FPS values', () => {
    expect(formatFps(-1)).toBe('—')
    expect(formatFps(Number.NaN)).toBe('—')
    expect(formatFps(Number.POSITIVE_INFINITY)).toBe('—')
  })
})

describe('formatMs', () => {
  it('returns a placeholder for null', () => {
    expect(formatMs(null)).toBe('—')
  })

  it('formats zero correctly', () => {
    expect(formatMs(0)).toBe('0 ms')
  })

  it('does not round latency values upward', () => {
    expect(formatMs(12.6)).toBe('12 ms')
    expect(formatMs(12.4)).toBe('12 ms')
  })

  it('rejects negative and non-finite latency values', () => {
    expect(formatMs(-1)).toBe('—')
    expect(formatMs(Number.NaN)).toBe('—')
  })
})

describe('counter formatting helpers', () => {
  it('distinguishes action acknowledgement, refinement, and elapsed latency', () => {
    expect(formatActionAckLatency(12.9)).toBe('12 ms')
    expect(formatRefineLatency(125.9)).toBe('125 ms')
    expect(formatElapsedTime(42.9)).toBe('42 ms')
  })

  it('formats inference steps and sampler only when valid', () => {
    expect(formatInferenceSteps(4)).toBe('4 steps')
    expect(formatInferenceSteps(1)).toBe('1 step')
    expect(formatInferenceSteps(0)).toBe('—')
    expect(formatInferenceSteps(1.5)).toBe('—')
    expect(formatSampler('ddim')).toBe('ddim')
    expect(formatSampler('consistency')).toBe('consistency')
    expect(formatSampler('euler')).toBe('—')
  })

  it('uses unavailable placeholders for missing telemetry', () => {
    expect(formatActionAckLatency(null)).toBe('—')
    expect(formatRefineLatency(null)).toBe('—')
    expect(formatElapsedTime(null)).toBe('—')
    expect(formatInferenceSteps(null)).toBe('—')
    expect(formatSampler(null)).toBe('—')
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
