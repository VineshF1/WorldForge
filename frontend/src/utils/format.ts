
function formatNonNegativeInteger(value: number | null): string | null {
  if (
    value === null ||
    !Number.isFinite(value) ||
    value < 0
  ) {
    return null
  }

  return String(Math.floor(value))
}

function formatNonNegativeDuration(value: number | null): string | null {
  if (
    value === null ||
    !Number.isFinite(value) ||
    value < 0
  ) {
    return null
  }

  return String(Math.floor(value))
}

export function formatFps(value: number | null): string {
  const formatted = formatNonNegativeInteger(value)
  return formatted === null ? '—' : `${formatted} FPS`
}

export function formatMs(value: number | null): string {
  const formatted = formatNonNegativeDuration(value)
  return formatted === null ? '—' : `${formatted} ms`
}

export function formatActionAckLatency(value: number | null): string {
  return formatMs(value)
}

export function formatRefineLatency(value: number | null): string {
  return formatMs(value)
}

export function formatElapsedTime(value: number | null): string {
  return formatMs(value)
}

export function formatInferenceSteps(value: number | null): string {
  if (
    value === null ||
    !Number.isFinite(value) ||
    !Number.isInteger(value) ||
    value < 1
  ) {
    return '—'
  }

  return `${value} ${value === 1 ? 'step' : 'steps'}`
}

export function formatSampler(value: string | null): string {
  if (value === 'ddim' || value === 'consistency') return value
  return '—'
}

export function formatAction(action: string | null): string {
  if (!action || action === 'NONE') return '—'

  return action.replaceAll('_', ' ')
}
