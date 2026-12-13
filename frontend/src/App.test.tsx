
import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import App from './App'

describe('WorldForge Dashboard', () => {
  it('renders the required WorldForge heading', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', {
        name: 'WorldForge — Action-Conditioned World Model',
      }),
    ).toBeInTheDocument()
  })

  it('renders the simulation canvas placeholder', () => {
    render(<App />)

    expect(screen.getByText('Waiting for stream')).toBeInTheDocument()
  })

  it('displays the current action and sequence', () => {
    render(<App />)

    expect(screen.getByText('NOOP')).toBeInTheDocument()
    expect(screen.getByText('Sequence: 0')).toBeInTheDocument()
  })

  it('displays the required connection status', () => {
    render(<App />)

    expect(screen.getByText('disconnected')).toBeInTheDocument()
    expect(screen.getByText('FPS')).toBeInTheDocument()
    expect(screen.getByText('Latency')).toBeInTheDocument()
  })

  it('displays the Week 1 sandbox footer', () => {
    render(<App />)

    expect(screen.getByText('Week 1 sandbox')).toBeInTheDocument()
  })
})
