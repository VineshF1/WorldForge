import { describe, expect, it } from 'vitest'
import {
  describeGeneratedRegion,
  parseFrameMetadata,
  type FrameMetadata,
} from './frames'

const baseMessage = {
  type: 'frame',
  frame_index: 12,
  action: 'TURN_RIGHT',
  action_index: 4,
  latent_grid: [16, 16],
  pixel_shape: [512, 512],
  generated: {
    label: 'generated (DiT hole refinement; unobserved regions synthesized, not ground truth)',
    filled: true,
    reason: 'refined',
    pixel_fraction: 0.25,
    latent_fraction: 0.3,
    bbox: [0, 0, 256, 256],
    latent_cells: 77,
    detail: null,
  },
  elapsed_ms: 12.5,
  refine_ms: 1649.5,
  num_inference_steps: 4,
  seed: 0,
}

function metadata(generated: Partial<FrameMetadata['generated']>): FrameMetadata {
  return {
    frame_index: 1,
    action: 'TURN_RIGHT',
    generated: {
      label: baseMessage.generated.label,
      filled: true,
      reason: 'refined',
      pixel_fraction: 0.25,
      latent_fraction: 0.3,
      detail: null,
      ...generated,
    },
  }
}

describe('parseFrameMetadata', () => {
  it('parses a backend frame metadata message', () => {
    expect(parseFrameMetadata(JSON.stringify(baseMessage))).toEqual({
      frame_index: 12,
      action: 'TURN_RIGHT',
      generated: {
        label: baseMessage.generated.label,
        filled: true,
        reason: 'refined',
        pixel_fraction: 0.25,
        latent_fraction: 0.3,
        detail: null,
      },
    })
  })

  it('ignores non-frame messages and malformed payloads', () => {
    expect(parseFrameMetadata(JSON.stringify({ type: 'ack', seq: 1 }))).toBeNull()
    expect(parseFrameMetadata(JSON.stringify({ type: 'frame' }))).toBeNull()
    expect(parseFrameMetadata('not json')).toBeNull()
    expect(parseFrameMetadata({ type: 'frame' })).toBeNull()
  })

  it('rejects frame metadata without generated fractions', () => {
    expect(
      parseFrameMetadata(
        JSON.stringify({
          ...baseMessage,
          generated: { ...baseMessage.generated, pixel_fraction: 'half' },
        }),
      ),
    ).toBeNull()
  })
})

describe('describeGeneratedRegion', () => {
  it('shows the generated label when holes were filled', () => {
    expect(describeGeneratedRegion(metadata({ filled: true, reason: 'refined' })))
      .toEqual({
        state: 'generated',
        title: 'Generated region · 25% of view',
        detail: baseMessage.generated.label,
      })
  })

  it('shows a refinement indicator while the fill is pending', () => {
    expect(
      describeGeneratedRegion(
        metadata({
          filled: false,
          reason: 'refining',
          pixel_fraction: 0.194,
          label: 'unobserved renderer region (refinement pending; observed geometry shown)',
        }),
      ),
    ).toEqual({
      state: 'pending',
      title: 'Refining unobserved region · 19% of view',
      detail: 'Observed geometry shown while the fill is generated.',
    })
  })

  it('labels unfilled holes honestly when the model is unavailable', () => {
    expect(
      describeGeneratedRegion(
        metadata({
          filled: false,
          reason: 'model_unavailable',
          label: 'unobserved renderer region (model unavailable; not filled)',
        }),
      ),
    ).toEqual({
      state: 'unfilled',
      title: 'Unobserved region not filled · 25% of view',
      detail: 'unobserved renderer region (model unavailable; not filled)',
    })
  })

  it('hides the label for photographed-only views and missing metadata', () => {
    expect(
      describeGeneratedRegion(
        metadata({ filled: false, reason: 'mask_empty', pixel_fraction: 0 }),
      ),
    ).toBeNull()
    expect(describeGeneratedRegion(null)).toBeNull()
  })
})
