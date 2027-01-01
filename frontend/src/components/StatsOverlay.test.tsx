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

    expect(screen.getAllByText('—')).toHaveLength(7)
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

  it('shows clearly labelled action, refinement, and generation counters', () => {
    render(
      <StatsOverlay
        fps={29.9}
        latencyMs={12.9}
        refineMs={125.9}
        elapsedMs={42.9}
        numInferenceSteps={4}
        sampler="consistency"
        connectionState="connected"
        currentAction="TURN_LEFT"
        frameCount={17}
      />,
    )

    expect(screen.getByText('29 FPS')).toBeInTheDocument()
    expect(screen.getByText('12 ms')).toBeInTheDocument()
    expect(screen.getByText('125 ms')).toBeInTheDocument()
    expect(screen.getByText('42 ms')).toBeInTheDocument()
    expect(screen.getByText('4 steps')).toBeInTheDocument()
    expect(screen.getByText('consistency')).toBeInTheDocument()
    expect(screen.getByText('Action ack')).toBeInTheDocument()
    expect(screen.getByText('Refine')).toBeInTheDocument()
    expect(screen.getByText('Elapsed')).toBeInTheDocument()
  })
})
