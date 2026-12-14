import { render, screen } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import App from './App'

vi.mock('./hooks/useWebRTC', () => ({
  useWebRTC: () => ({
    connectionStatus: 'disconnected',
    stream: null,
    latency: null,
    error: null,
    disconnect: () => {},
  }),
}))

describe('WorldForge Dashboard', () => {
  it('renders the required WorldForge heading', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', {
        name: 'WorldForge - Action-Conditioned World Model',
      }),
    ).toBeInTheDocument()
  })

  it('renders the simulation canvas placeholder', () => {
    render(<App />)

    expect(screen.getByText('Waiting for stream')).toBeInTheDocument()
  })

  it('displays the current action, sequence and stream status', () => {
    render(<App />)

    expect(screen.getByText('NONE')).toBeInTheDocument()
    expect(screen.getByText('Current action')).toBeInTheDocument()
    expect(screen.getByText('Sequence')).toBeInTheDocument()
    expect(screen.getByText('Stream')).toBeInTheDocument()
    expect(screen.getByText('waiting')).toBeInTheDocument()
  })

  it('displays the required connection status and telemetry', () => {
    render(<App />)

    expect(screen.getByText('disconnected')).toBeInTheDocument()
    expect(screen.getByText('fps')).toBeInTheDocument()
    expect(screen.getByText('latency')).toBeInTheDocument()
  })
})
