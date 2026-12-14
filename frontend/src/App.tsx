import './App.css'
import WorldCanvas from './components/WorldCanvas'
import { actionLabel, useKeyboardActions } from './hooks/useKeyboardActions'
import { useWebRTC } from './hooks/useWebRTC'

const KEY_LEGEND = [
  { keys: 'W ↑', label: 'Forward' },
  { keys: 'S ↓', label: 'Back' },
  { keys: 'A ←', label: 'Turn left' },
  { keys: 'D →', label: 'Turn right' },
  { keys: 'E', label: 'Pick object' },
  { keys: 'Esc', label: 'Stop' },
  { keys: 'R', label: 'Reset' },
]

function App() {
  const { lastAction, seq } = useKeyboardActions()
  const { connectionStatus, stream, latency, error } = useWebRTC()

  const streamStatus = stream ? 'receiving' : 'waiting'

  return (
    <main className="app">
      <header className="masthead">
        <h1
          className="wordmark"
          aria-label="WorldForge - Action-Conditioned World Model"
        >
          <span>WorldForge -</span>
          <span className="wordmark-sub"> Action-Conditioned World Model</span>
        </h1>

        <p className="connection" data-state={connectionStatus}>
          <span className="connection-dot" aria-hidden="true" />
          {connectionStatus}
        </p>
      </header>

      <div className="layout">
        <WorldCanvas stream={stream} latency={latency} />

        <aside className="rail">
          <section className="readout">
            <p className="readout-label">Current action</p>
            <p
              className="action"
              data-active={lastAction !== 'NOOP'}
              aria-live="polite"
            >
              {actionLabel(lastAction)}
            </p>
          </section>

          <dl className="status" aria-label="Stream status">
            <div className="status-row">
              <dt>Sequence</dt>
              <dd>{seq}</dd>
            </div>
            <div className="status-row">
              <dt>Stream</dt>
              <dd>{streamStatus}</dd>
            </div>
          </dl>

          <dl className="legend" aria-label="Keyboard controls">
            {KEY_LEGEND.map(({ keys, label }) => (
              <div className="legend-item" key={label}>
                <dt>
                  <kbd>{keys}</kbd>
                </dt>
                <dd>{label}</dd>
              </div>
            ))}
          </dl>

          {error && (
            <p role="alert" className="readout-label">
              Connection error: {error}
            </p>
          )}
        </aside>
      </div>
    </main>
  )
}

export default App
