
import './App.css'
import WorldCanvas from './components/WorldCanvas'
import { useKeyboardActions } from './hooks/useKeyboardActions'

function App() {
  const { lastAction, seq } = useKeyboardActions()

  return (
    <main className="worldforge">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">W</div>
          <h1>WorldForge — Action-Conditioned World Model</h1>
        </div>
      </header>

      <section className="workspace">
        <div className="simulation-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">SIMULATION VIEWPORT</span>
              <h2>World Simulation</h2>
            </div>
          </div>

          <WorldCanvas lastAction={lastAction} seq={seq} />
        </div>

        <aside className="control-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">SYSTEM MONITOR</span>
              <h2>Simulation Status</h2>
            </div>
          </div>

          <div className="action-card">
            <span className="eyebrow">CURRENT ACTION</span>
            <strong className="action">{lastAction}</strong>
          </div>

          <div className="status-list">
            <div className="status-item">
              <span>Connection</span>
              <strong>disconnected</strong>
            </div>

            <div className="status-item">
              <span>FPS</span>
              <strong>—</strong>
            </div>

            <div className="status-item">
              <span>Latency</span>
              <strong>—</strong>
            </div>

            <div className="status-item">
              <span>Sequence</span>
              <strong>{seq}</strong>
            </div>
          </div>
        </aside>
      </section>

      <footer className="footer">
        <span>Week 1 sandbox</span>
      </footer>
    </main>
  )
}

export default App
