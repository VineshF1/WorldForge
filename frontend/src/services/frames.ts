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
  elapsed_ms?: number | null
  num_inference_steps?: number
  refine_ms?: number | null
  sampler?: 'ddim' | 'consistency'
}

export interface GeneratedRegionNotice {
  state: 'pending' | 'generated' | 'unfilled'
  title: string
  detail: string
}

interface RefinementMetadataValues {
  num_inference_steps?: unknown
  refine_ms?: unknown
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

  const parsed: FrameMetadata = {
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

  const elapsedMs = message.elapsed_ms
  if (elapsedMs === null) {
    parsed.elapsed_ms = null
  } else if (
    typeof elapsedMs === 'number' &&
    Number.isFinite(elapsedMs) &&
    elapsedMs >= 0
  ) {
    parsed.elapsed_ms = elapsedMs
  }

  // Refinement telemetry and sampler are best-effort: malformed optional
  // values are omitted individually so older or partial frame messages remain
  // valid.
  const numInferenceSteps = message.num_inference_steps
  if (
    typeof numInferenceSteps === 'number' &&
    Number.isFinite(numInferenceSteps) &&
    Number.isInteger(numInferenceSteps) &&
    numInferenceSteps > 0
  ) {
    parsed.num_inference_steps = numInferenceSteps
  }

  const refineMs = message.refine_ms
  if (refineMs === null) {
    parsed.refine_ms = null
  } else if (
    typeof refineMs === 'number' &&
    Number.isFinite(refineMs) &&
    refineMs >= 0
  ) {
    parsed.refine_ms = refineMs
  }

  const sampler = message.sampler
  if (sampler === 'ddim' || sampler === 'consistency') {
    parsed.sampler = sampler
  }

  return parsed
}

export function formatRefinementMetadata(
  metadata: RefinementMetadataValues | null | undefined,
): string | null {
  if (!metadata) return null

  const details: string[] = []
  const numInferenceSteps = metadata.num_inference_steps

  if (
    typeof numInferenceSteps === 'number' &&
    Number.isFinite(numInferenceSteps) &&
    Number.isInteger(numInferenceSteps) &&
    numInferenceSteps > 0
  ) {
    details.push(`${numInferenceSteps} ${numInferenceSteps === 1 ? 'step' : 'steps'}`)
  }

  const refineMs = metadata.refine_ms
  if (
    typeof refineMs === 'number' &&
    Number.isFinite(refineMs) &&
    refineMs >= 0
  ) {
    details.push(`${refineMs} ms`)
  }

  return details.length > 0 ? details.join(' · ') : null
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
