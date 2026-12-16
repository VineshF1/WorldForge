
import { render, screen, fireEvent } from '@testing-library/react'
import { beforeEach, describe, it, expect, vi } from 'vitest'
import VideoStage from './VideoStage'

describe('VideoStage', () => {
  const defaultProps = {
    stream: null,
    connectionStatus: 'disconnected' as const,
    latency: null,
    error: null,
    currentAction: 'NONE',
    connect: vi.fn(),
    disconnect: vi.fn(),
    onReset: vi.fn(),
  }

  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('shows the waiting placeholder without a stream', () => {
    render(<VideoStage {...defaultProps} />)

    expect(screen.getByText('Waiting for stream')).toBeInTheDocument()
  })

  it('calls connect when Start is clicked', () => {
    render(<VideoStage {...defaultProps} />)

    fireEvent.click(screen.getByRole('button', { name: 'Start' }))

    expect(defaultProps.connect).toHaveBeenCalledOnce()
  })

  it('attaches the supplied stream to the video element', () => {
    const stream = {
      getTracks: vi.fn(() => []),
    } as unknown as MediaStream

    const { container } = render(
      <VideoStage
        {...defaultProps}
        stream={stream}
        connectionStatus="connected"
      />,
    )

    const video = container.querySelector('video')

    expect(video).not.toBeNull()
    expect(video?.srcObject).toBe(stream)
  })

  it('calls onReset and disconnects when Reset is clicked', () => {
    render(
      <VideoStage
        {...defaultProps}
        connectionStatus="connected"
      />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Reset' }))

    expect(defaultProps.onReset).toHaveBeenCalledOnce()
    expect(defaultProps.disconnect).toHaveBeenCalledOnce()
  })

  it('displays the performance statistics', () => {
    render(
      <VideoStage
        {...defaultProps}
        connectionStatus="connected"
      />,
    )

    expect(
      screen.getByLabelText('Performance statistics'),
    ).toBeInTheDocument()

    expect(screen.getByText('FPS')).toBeInTheDocument()
    expect(screen.getByText('Latency')).toBeInTheDocument()
    expect(screen.getByText('Connection')).toBeInTheDocument()
    expect(screen.getByText('Action')).toBeInTheDocument()
    expect(screen.getByText('Frames')).toBeInTheDocument()
  })

  it('displays the current action in the performance overlay', () => {
    render(
      <VideoStage
        {...defaultProps}
        currentAction="MOVE_FORWARD"
      />,
    )

    expect(screen.getByText('MOVE FORWARD')).toBeInTheDocument()
  })
})
