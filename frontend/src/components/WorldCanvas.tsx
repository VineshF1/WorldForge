function WorldCanvas() {
  return (
    <section className="stage" aria-label="World simulation canvas">
      <div className="stage-frame">
        <div className="stage-overlay">
          <span className="metric">
            <span>fps</span>
            <span className="metric-value">--</span>
          </span>
          <span className="metric">
            <span>latency</span>
            <span className="metric-value">--</span>
          </span>
        </div>

        <p className="stage-placeholder">Waiting for stream</p>
      </div>
    </section>
  )
}

export default WorldCanvas
