export interface GeneratedRegionMetadata {
  label: string
  filled: boolean
  reason: string
  pixel_fraction: number
  latent_fraction: number
  detail: string | null
}

export interface FrameMetadata {
  frame_index: number
  action: string
  generated: GeneratedRegionMetadata
}

export interface GeneratedRegionNotice {
  state: 'pending' | 'generated' | 'unfilled'
  title: string
  detail: string
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

export function parseFrameMetadata(data: unknown): FrameMetadata | null {
  if (typeof data !== 'string') return null

  let message: unknown

  try {
    message = JSON.parse(data)
  } catch {
    return null
  }

  if (!isRecord(message) || message.type !== 'frame') return null
  if (
    typeof message.frame_index !== 'number' ||
    typeof message.action !== 'string'
  ) {
    return null
  }

  const generated = message.generated

  if (!isRecord(generated)) return null
  if (
    typeof generated.label !== 'string' ||
    typeof generated.filled !== 'boolean' ||
    typeof generated.reason !== 'string' ||
    typeof generated.pixel_fraction !== 'number' ||
    !Number.isFinite(generated.pixel_fraction)
  ) {
    return null
  }

  return {
    frame_index: message.frame_index,
    action: message.action,
    generated: {
      label: generated.label,
      filled: generated.filled,
      reason: generated.reason,
      pixel_fraction: generated.pixel_fraction,
      latent_fraction:
        typeof generated.latent_fraction === 'number'
          ? generated.latent_fraction
          : 0,
      detail: typeof generated.detail === 'string' ? generated.detail : null,
    },
  }
}

export function describeGeneratedRegion(
  metadata: FrameMetadata | null,
): GeneratedRegionNotice | null {
  if (!metadata) return null

  const { generated } = metadata

  if (generated.reason === 'mask_empty') return null

  const percent = Math.round(generated.pixel_fraction * 100)

  if (generated.reason === 'refining' && !generated.filled) {
    return {
      state: 'pending',
      title: `Refining unobserved region · ${percent}% of view`,
      detail: 'Observed geometry shown while the fill is generated.',
    }
  }

  if (generated.filled) {
    return {
      state: 'generated',
      title: `Generated region · ${percent}% of view`,
      detail: generated.label,
    }
  }

  return {
    state: 'unfilled',
    title: `Unobserved region not filled · ${percent}% of view`,
    detail: generated.label,
  }
}
