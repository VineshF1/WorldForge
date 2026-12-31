import type { ReactNode } from 'react'

interface ComparisonStageProps {
  imaginedWorld: ReactNode
  observedFixture?: ReactNode
}

function ComparisonStage({
  imaginedWorld,
  observedFixture,
}: ComparisonStageProps) {
  return (
    <section className="comparison-stage" aria-label="World comparison">
      <section
        className="comparison-pane comparison-pane-observed"
        aria-labelledby="ground-truth-heading"
      >
        <header className="comparison-pane-header">
          <h2 id="ground-truth-heading">Ground Truth</h2>
          <p>Observed geometry / reconstruction</p>
        </header>

        <div className="comparison-pane-content">
          {observedFixture ?? (
            <div className="comparison-unavailable" role="status">
              <p>Observed fixture unavailable</p>
              <p>
                Unobserved holes remain unfilled until fixture-based observed
                content is provided.
              </p>
            </div>
          )}
        </div>
      </section>

      <section
        className="comparison-pane comparison-pane-imagined"
        aria-labelledby="imagined-world-heading"
      >
        <header className="comparison-pane-header">
          <h2 id="imagined-world-heading">Imagined World</h2>
          <p>Live streamed refinement</p>
        </header>

        <div className="comparison-pane-content">
          {imaginedWorld}
        </div>
      </section>
    </section>
  )
}

export default ComparisonStage
