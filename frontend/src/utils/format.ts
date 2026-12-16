
export function formatFps(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return '—'

  return `${Math.round(value)} FPS`
}

export function formatMs(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return '—'

  return `${Math.round(value)} ms`
}

export function formatAction(action: string | null): string {
  if (!action || action === 'NONE') return '—'

  return action.replaceAll('_', ' ')
}
