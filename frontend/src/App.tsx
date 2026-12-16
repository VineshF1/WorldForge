
import './App.css'
import VideoStage from './components/VideoStage'
import StageErrorBoundary from './components/StageErrorBoundary'
import { actionLabel, useKeyboardActions } from './hooks/useKeyboardActions'
import { useActionChannel } from './hooks/useActionChannel'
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
  const { lastAction, seq, reset } = useKeyboardActions()

  const {
    connectionStatus,
    stream,
    dataChannel,
    latency,
    error,
    connect,
    disconnect,
  } = useWebRTC()

  const {
    lastAck,
    avgLatency,
    sendManualAction,
  } = useActionChannel(dataChannel, seq, lastAction)

  const handleReset = () => {
    sendManualAction('RESET', seq + 1)
    reset()
  }

  const streamStatus = stream ? 'receiving' : 'waiting'

  return (
    <main className="app">
      <header className="masthead">
        <h1
          className="wordmark"
          aria-label="WorldForge - Action-Conditioned World Model"
        >
          <span>WorldForge -</span>
          <span className="wordmark-sub">
            {' '}Action-Conditioned World Model
          </span>
        </h1>

        <p className="connection" data-state={connectionStatus}>
          <span className="connection-dot" aria-hidden="true" />
          {connectionStatus}
        </p>
      </header>

      <div className="layout">
        <StageErrorBoundary>
          <VideoStage
            stream={stream}
            connectionStatus={connectionStatus}
            latency={avgLatency ?? latency}
            error={error}
            currentAction={lastAction}
            connect={connect}
            disconnect={disconnect}
            onReset={handleReset}
          />
        </StageErrorBoundary>

        <aside className="rail">
          <section className="readout">
            <p className="readout-label">Current action</p>
            <p
              className="action"
              data-active={lastAction !== 'NONE'}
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
              <dt>Last acknowledgement</dt>
              <dd>
                {lastAck === null
                  ? 'waiting'
                  : lastAck.accepted
                    ? 'accepted'
                    : `rejected: ${lastAck.error || 'unknown error'}`}
              </dd>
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
        </aside>
      </div>

      <footer className="app-footer">
        Week 1 sandbox
      </footer>
    </main>
  )
}

export default App
