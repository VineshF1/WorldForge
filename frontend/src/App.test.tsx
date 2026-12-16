
import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import App from './App'

const { mockDataChannel } = vi.hoisted(() => ({
  mockDataChannel: {
    readyState: 'open',
    send: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  },
}))

vi.mock('./hooks/useWebRTC', () => ({
  useWebRTC: () => ({
    connectionStatus: 'connected',
    stream: null,
    latency: null,
    error: null,
    disconnect: vi.fn(),
    connect: vi.fn(),
    dataChannel: mockDataChannel,
  }),
}))

vi.mock('./hooks/useKeyboardActions', () => ({
  actionLabel: (action: string) => action,
  useKeyboardActions: () => ({
    lastAction: 'NONE',
    seq: 4,
    reset: vi.fn(),
  }),
}))

describe('WorldForge Dashboard', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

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
    expect(screen.getAllByText('waiting')).toHaveLength(2)
  })

  it('displays the required connection status and telemetry', () => {
    const { container } = render(<App />)

    expect(
      container.querySelector('.connection'),
    ).toHaveTextContent('connected')

    expect(screen.getByText('FPS')).toBeInTheDocument()
    expect(screen.getByText('Latency')).toBeInTheDocument()
    expect(screen.getByText('Connection')).toBeInTheDocument()
    expect(screen.getByText('Frames')).toBeInTheDocument()
  })

  it('sends RESET over the DataChannel when Reset is clicked', () => {
    render(<App />)

    fireEvent.click(screen.getByRole('button', { name: 'Reset' }))

    expect(mockDataChannel.send).toHaveBeenCalledOnce()

    const message = JSON.parse(mockDataChannel.send.mock.calls[0][0])

    expect(message).toMatchObject({
      type: 'action',
      action: 'RESET',
      seq: 5,
    })

    expect(message.t).toEqual(expect.any(Number))
  })
})
