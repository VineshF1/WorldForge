import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import StatsOverlay from './StatsOverlay'

describe('StatsOverlay', () => {
  it('shows unavailable placeholders for missing telemetry', () => {
    render(
      <StatsOverlay
        fps={null}
        latencyMs={null}
        connectionState="disconnected"
        currentAction="NONE"
        frameCount={0}
      />,
    )

    expect(screen.getAllByText('—')).toHaveLength(3)
  })

  it('does not render NaN or undefined values', () => {
    render(
      <StatsOverlay
        fps={Number.NaN}
        latencyMs={Number.POSITIVE_INFINITY}
        connectionState="disconnected"
        currentAction="NONE"
        frameCount={0}
      />,
    )

    expect(screen.getByLabelText('Performance statistics')).not.toHaveTextContent(
      /(?:NaN|undefined)/i,
    )
  })
})
