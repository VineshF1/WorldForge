
import './App.css'
import { useKeyboardControls } from './hooks/useKeyboardControls'


const KEY_GROUPS = [
  {
    label: 'MOVEMENT',
    keys: [
      { label: 'W', key: 'w' },
      { label: 'A', key: 'a' },
      { label: 'S', key: 's' },
      { label: 'D', key: 'd' },
    ],
  },
  {
    label: 'ARROW KEYS',
    keys: [
      { label: '↑', key: 'arrowup' },
      { label: '←', key: 'arrowleft' },
      { label: '↓', key: 'arrowdown' },
      { label: '→', key: 'arrowright' },
    ],
  },
  {
    label: 'INTERACTION',
    keys: [
      { label: 'E', key: 'e' },
      { label: 'ESC', key: 'escape' },
      { label: 'R', key: 'r' },
    ],
  },
]


function App() {
  const { currentAction, pressedKeys } = useKeyboardControls()

  const isActive = currentAction !== 'NOOP'

  return (
    <main className="worldforge">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">W</div>
          <div>
            <h1>WorldForge</h1>
            <span>GENERATIVE WORLD SIMULATOR</span>
          </div>
        </div>

        <div className="connection-status">
          <span className="status-dot" />
          FRONTEND READY
        </div>
      </header>

      <section className="workspace">
        <div className="simulation-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">SIMULATION VIEWPORT</span>
              <h2>Environment Preview</h2>
            </div>
            <span className="resolution">640 × 480</span>
          </div>

          <div className="viewport">
            <div className="viewport-grid" />
            <div className="viewport-content">
              <div className="world-icon">W</div>
              <h2>WORLD SIMULATION</h2>
              <p>Waiting for simulation stream...</p>
              <span className="stream-status">NO VIDEO STREAM CONNECTED</span>
            </div>
            <span className="viewport-label">LIVE VIEWPORT</span>
            <span className="viewport-coordinate">X: 000 · Y: 000</span>
          </div>

          <div className="viewport-footer">
            <span>ENGINE: ACTION-CONDITIONED WORLD MODEL</span>
            <span>STREAM: INACTIVE</span>
          </div>
        </div>

        <aside className="control-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">INPUT MONITOR</span>
              <h2>Controls</h2>
            </div>
            <span className="live-indicator">LIVE</span>
          </div>

          <div className="action-card">
            <span className="eyebrow">CURRENT ACTION</span>
            <strong className={isActive ? 'action active' : 'action'}>
              {currentAction}
            </strong>
            <span className="action-description">
              {isActive ? 'Input detected' : 'Waiting for keyboard input'}
            </span>
          </div>

          <div className="keyboard-section">
            <span className="eyebrow">KEYBOARD INPUT</span>

            {KEY_GROUPS.map((group) => (
              <div className="key-group" key={group.label}>
                <span className="key-label">{group.label}</span>
                <div className="key-list">
                  
{group.keys.map(({ label, key }) => {
  const isPressed = pressedKeys.includes(key)

  return (
    <span
      className={`key ${isPressed ? 'pressed' : ''}`}
      key={key}
    >
      {label}
    </span>
  )
})}

                </div>
              </div>
            ))}
          </div>

          <div className="input-footer">
            <span className={`status-dot ${isActive ? 'active-dot' : ''}`} />
            {pressedKeys.length > 0
              ? `${pressedKeys.length} KEY(S) PRESSED`
              : 'NO ACTIVE INPUT'}
          </div>
        </aside>
      </section>

      <footer className="footer">
        <span>WORLDFORGE · FRONTEND PROTOTYPE</span>
        <span>WEBRTC CONNECTION: NOT IMPLEMENTED</span>
      </footer>
    </main>
  )
}

export default App
