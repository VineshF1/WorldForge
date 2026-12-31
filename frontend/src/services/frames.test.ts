import { describe, expect, it } from 'vitest'
import {
  describeGeneratedRegion,
  formatRefinementMetadata,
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
  it('parses refinement telemetry and preserves the generated label', () => {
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
      elapsed_ms: 12.5,
      num_inference_steps: 4,
      refine_ms: 1649.5,
    })
  })

  it('accepts legacy frame messages without refinement telemetry', () => {
    const legacyMessage = {
      ...baseMessage,
      elapsed_ms: undefined,
      num_inference_steps: undefined,
      refine_ms: undefined,
    }

    const parsed = parseFrameMetadata(JSON.stringify(legacyMessage))

    expect(parsed).not.toBeNull()
    expect(parsed).not.toHaveProperty('elapsed_ms')
    expect(parsed).not.toHaveProperty('num_inference_steps')
    expect(parsed).not.toHaveProperty('refine_ms')
    expect(parsed?.generated.label).toBe(baseMessage.generated.label)
  })

  it.each([
    { name: 'a valid duration', value: 12.5, expected: 12.5 },
    { name: 'zero', value: 0, expected: 0 },
  ])('parses $name elapsed_ms', ({ value, expected }) => {
    const parsed = parseFrameMetadata(
      JSON.stringify({ ...baseMessage, elapsed_ms: value }),
    )

    expect(parsed?.elapsed_ms).toBe(expected)
  })

  it('preserves null elapsed_ms', () => {
    const parsed = parseFrameMetadata(
      JSON.stringify({ ...baseMessage, elapsed_ms: null }),
    )

    expect(parsed?.elapsed_ms).toBeNull()
  })

  it.each([
    { name: 'missing', message: { elapsed_ms: undefined } },
    { name: 'negative', message: { elapsed_ms: -0.1 } },
    { name: 'string', message: { elapsed_ms: '12.5' } },
  ])('omits $name elapsed_ms safely', ({ message }) => {
    const parsed = parseFrameMetadata(
      JSON.stringify({ ...baseMessage, ...message }),
    )

    expect(parsed).not.toBeNull()
    expect(parsed).not.toHaveProperty('elapsed_ms')
    expect(parsed?.generated.label).toBe(baseMessage.generated.label)
  })

  it('omits non-finite elapsed_ms without rejecting frame metadata', () => {
    const nonFiniteMessage = JSON.stringify(baseMessage)
      .replace('"elapsed_ms":12.5', '"elapsed_ms":1e999')

    const parsed = parseFrameMetadata(nonFiniteMessage)

    expect(parsed).not.toBeNull()
    expect(parsed).not.toHaveProperty('elapsed_ms')
    expect(parsed?.generated.label).toBe(baseMessage.generated.label)
  })

  it('accepts elapsed_ms as the only valid optional telemetry field', () => {
    const parsed = parseFrameMetadata(
      JSON.stringify({
        ...baseMessage,
        elapsed_ms: 42,
        num_inference_steps: undefined,
        refine_ms: undefined,
        sampler: undefined,
      }),
    )

    expect(parsed?.elapsed_ms).toBe(42)
    expect(parsed).not.toHaveProperty('num_inference_steps')
    expect(parsed).not.toHaveProperty('refine_ms')
    expect(parsed).not.toHaveProperty('sampler')
  })

  it.each(['ddim', 'consistency'] as const)(
    'accepts the %s sampler and preserves telemetry and generated metadata',
    (sampler) => {
      const parsed = parseFrameMetadata(
        JSON.stringify({ ...baseMessage, sampler }),
      )

      expect(parsed?.sampler).toBe(sampler)
      expect(parsed?.num_inference_steps).toBe(4)
      expect(parsed?.refine_ms).toBe(1649.5)
      expect(parsed?.generated.label).toBe(baseMessage.generated.label)
    },
  )

  it('accepts frame messages without a sampler', () => {
    const parsed = parseFrameMetadata(JSON.stringify(baseMessage))

    expect(parsed).not.toBeNull()
    expect(parsed).not.toHaveProperty('sampler')
    expect(parsed?.generated.label).toBe(baseMessage.generated.label)
  })

  it('ignores a non-string sampler without rejecting the frame', () => {
    const parsed = parseFrameMetadata(
      JSON.stringify({ ...baseMessage, sampler: 8 }),
    )

    expect(parsed).not.toBeNull()
    expect(parsed).not.toHaveProperty('sampler')
    expect(parsed?.generated.label).toBe(baseMessage.generated.label)
  })

  it('ignores an unknown sampler string without rejecting the frame', () => {
    const parsed = parseFrameMetadata(
      JSON.stringify({ ...baseMessage, sampler: 'euler' }),
    )

    expect(parsed).not.toBeNull()
    expect(parsed).not.toHaveProperty('sampler')
    expect(parsed?.generated.label).toBe(baseMessage.generated.label)
  })

  it('preserves generated labels and telemetry when the sampler is malformed', () => {
    const parsed = parseFrameMetadata(
      JSON.stringify({
        ...baseMessage,
        sampler: { name: 'ddim' },
        num_inference_steps: 5,
        refine_ms: 42,
      }),
    )

    expect(parsed).not.toBeNull()
    expect(parsed).not.toHaveProperty('sampler')
    expect(parsed?.num_inference_steps).toBe(5)
    expect(parsed?.refine_ms).toBe(42)
    expect(parsed?.generated.label).toBe(baseMessage.generated.label)
  })

  it('accepts refinement duration when num_inference_steps is missing', () => {
    const parsed = parseFrameMetadata(
      JSON.stringify({
        ...baseMessage,
        num_inference_steps: undefined,
        refine_ms: 1649.5,
      }),
    )

    expect(parsed).not.toBeNull()
    expect(parsed).not.toHaveProperty('num_inference_steps')
    expect(parsed?.refine_ms).toBe(1649.5)
    expect(parsed?.generated.label).toBe(baseMessage.generated.label)
  })

  it('preserves a null refine duration', () => {
    const parsed = parseFrameMetadata(
      JSON.stringify({ ...baseMessage, refine_ms: null }),
    )

    expect(parsed?.refine_ms).toBeNull()
    expect(parsed?.num_inference_steps).toBe(4)
    expect(parsed?.generated.label).toBe(baseMessage.generated.label)
  })

  it('accepts the minimum inference step count', () => {
    const parsed = parseFrameMetadata(
      JSON.stringify({ ...baseMessage, num_inference_steps: 1 }),
    )

    expect(parsed?.num_inference_steps).toBe(1)
  })

  it('accepts a zero refinement duration', () => {
    const parsed = parseFrameMetadata(
      JSON.stringify({ ...baseMessage, refine_ms: 0 }),
    )

    expect(parsed?.refine_ms).toBe(0)
  })

  it.each([0, -1, 1.5, '4', null])(
    'omits invalid num_inference_steps value %s without rejecting the frame or label',
    (value) => {
      const parsed = parseFrameMetadata(
        JSON.stringify({ ...baseMessage, num_inference_steps: value }),
      )

      expect(parsed).not.toBeNull()
      expect(parsed).not.toHaveProperty('num_inference_steps')
      expect(parsed?.generated.label).toBe(baseMessage.generated.label)
    },
  )

  it.each([-0.1, '1649.5', true, {}])(
    'omits invalid refine_ms value %s without rejecting the frame or label',
    (value) => {
      const parsed = parseFrameMetadata(
        JSON.stringify({ ...baseMessage, refine_ms: value }),
      )

      expect(parsed).not.toBeNull()
      expect(parsed).not.toHaveProperty('refine_ms')
      expect(parsed?.generated.label).toBe(baseMessage.generated.label)
    },
  )

  it('omits non-finite JSON numbers without rejecting generated metadata', () => {
    const nonFiniteMessage = JSON.stringify(baseMessage)
      .replace('"elapsed_ms":12.5', '"elapsed_ms":1e999')
      .replace('"num_inference_steps":4', '"num_inference_steps":1e999')
      .replace('"refine_ms":1649.5', '"refine_ms":1e999')

    const parsed = parseFrameMetadata(nonFiniteMessage)

    expect(parsed).not.toBeNull()
    expect(parsed).not.toHaveProperty('elapsed_ms')
    expect(parsed).not.toHaveProperty('num_inference_steps')
    expect(parsed).not.toHaveProperty('refine_ms')
    expect(parsed?.generated.label).toBe(baseMessage.generated.label)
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

describe('formatRefinementMetadata', () => {
  it('formats the actual step count and refinement duration when both are valid', () => {
    expect(
      formatRefinementMetadata({ num_inference_steps: 3, refine_ms: 125 }),
    ).toBe('3 steps · 125 ms')
  })

  it('returns no detail when both optional fields are absent', () => {
    expect(formatRefinementMetadata({})).toBeNull()
    expect(formatRefinementMetadata(undefined)).toBeNull()
  })

  it('omits a null refinement duration while keeping valid steps', () => {
    expect(
      formatRefinementMetadata({ num_inference_steps: 4, refine_ms: null }),
    ).toBe('4 steps')
  })

  it('formats only the step count when refinement duration is absent', () => {
    expect(formatRefinementMetadata({ num_inference_steps: 1 })).toBe('1 step')
  })

  it('formats only refinement duration when the step count is absent', () => {
    expect(formatRefinementMetadata({ refine_ms: 0 })).toBe('0 ms')
  })

  it.each([
    { num_inference_steps: 0, refine_ms: -1 },
    { num_inference_steps: 1.5, refine_ms: '125' },
    { num_inference_steps: '3', refine_ms: true },
    { num_inference_steps: null, refine_ms: {} },
  ])('omits invalid optional values without inventing details: %o', (values) => {
    expect(formatRefinementMetadata(values)).toBeNull()
  })

  it('keeps a valid field when its companion field is invalid', () => {
    expect(
      formatRefinementMetadata({ num_inference_steps: -2, refine_ms: 123.5 }),
    ).toBe('123.5 ms')
    expect(
      formatRefinementMetadata({ num_inference_steps: 2, refine_ms: 'unknown' }),
    ).toBe('2 steps')
  })

  it('omits non-finite values while preserving any finite companion value', () => {
    expect(
      formatRefinementMetadata({
        num_inference_steps: Number.NaN,
        refine_ms: Number.POSITIVE_INFINITY,
      }),
    ).toBeNull()
    expect(
      formatRefinementMetadata({
        num_inference_steps: Number.POSITIVE_INFINITY,
        refine_ms: 125,
      }),
    ).toBe('125 ms')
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

  it.each([
    {
      state: 'generated' as const,
      generated: { filled: true, reason: 'refined' },
    },
    {
      state: 'pending' as const,
      generated: { filled: false, reason: 'refining' },
    },
    {
      state: 'unfilled' as const,
      generated: { filled: false, reason: 'model_unavailable' },
    },
  ])('keeps $state notice text neutral about real-world effects', ({ state, generated }) => {
    const notice = describeGeneratedRegion(metadata(generated))

    expect(notice?.state).toBe(state)
    expect(`${notice?.title} ${notice?.detail}`).not.toMatch(
      /photographed|physics|persist|real-world|manipulat/i,
    )
  })
})
