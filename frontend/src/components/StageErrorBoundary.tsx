
import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  children: ReactNode
}

interface State {
  hasError: boolean
}

class StageErrorBoundary extends Component<Props, State> {
  state: State = {
    hasError: false,
  }

  static getDerivedStateFromError(): State {
    return { hasError: true }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('WorldForge stage rendering error:', error, info)
  }

  render() {
    if (this.state.hasError) {
      return (
        <section className="stage" role="alert">
          <div className="stage-frame stage-error-fallback">
            <p>The simulation stage encountered an error.</p>
            <button
              type="button"
              onClick={() => this.setState({ hasError: false })}
            >
              Try again
            </button>
          </div>
        </section>
      )
    }

    return this.props.children
  }
}

export default StageErrorBoundary
