import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import ComparisonStage from './ComparisonStage'

describe('ComparisonStage', () => {
  it('renders both pane headings and subtitles', () => {
    render(
      <ComparisonStage
        imaginedWorld={<div>Live imagined world</div>}
      />,
    )

    expect(
      screen.getByRole('heading', { name: 'Ground Truth' }),
    ).toBeInTheDocument()
    expect(
      screen.getByText('Observed geometry / reconstruction'),
    ).toBeInTheDocument()
    expect(
      screen.getByRole('heading', { name: 'Imagined World' }),
    ).toBeInTheDocument()
    expect(screen.getByText('Live streamed refinement')).toBeInTheDocument()
  })

  it('shows an honest unavailable state when no observed fixture exists', () => {
    render(
      <ComparisonStage
        imaginedWorld={<div>Live imagined world</div>}
      />,
    )

    expect(screen.getByText('Observed fixture unavailable')).toBeInTheDocument()
    expect(
      screen.getByText(/Unobserved holes remain unfilled/),
    ).toBeInTheDocument()
  })

  it('keeps generated-region labels in the imagined pane', () => {
    render(
      <ComparisonStage
        observedFixture={<div>Observed fixture</div>}
        imaginedWorld={
          <div data-testid="imagined-generated-label">
            Generated region
          </div>
        }
      />,
    )

    const observedPane = screen
      .getByRole('heading', { name: 'Ground Truth' })
      .closest('section')
    const imaginedPane = screen
      .getByRole('heading', { name: 'Imagined World' })
      .closest('section')

    expect(observedPane).not.toBeNull()
    expect(imaginedPane).not.toBeNull()
    expect(observedPane).not.toHaveTextContent('Generated region')
    expect(imaginedPane).toHaveTextContent('Generated region')
  })

  it('does not invent observed content for a missing fixture', () => {
    render(
      <ComparisonStage
        imaginedWorld={<div data-testid="imagined-world">Live</div>}
      />,
    )

    expect(screen.queryByText(/generated pixel/i)).not.toBeInTheDocument()
    expect(screen.queryByText(/pending refinement/i)).not.toBeInTheDocument()
    expect(screen.getByTestId('imagined-world')).toBeInTheDocument()
  })
})
