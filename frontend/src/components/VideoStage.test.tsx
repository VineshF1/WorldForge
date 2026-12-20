
import { render, screen, fireEvent } from '@testing-library/react'
import { beforeEach, describe, it, expect, vi } from 'vitest'
import VideoStage from './VideoStage'

vi.mock('./SceneViewer', () => ({
  default: ({ sceneId }: { sceneId: string }) => (
    <div data-testid="mock-scene-viewer">
      Scene {sceneId}
    </div>
  ),
}))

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

  it('displays the reconstructed scene when no stream is active', async () => {
    const { container } = render(
      <VideoStage
        {...defaultProps}
        sceneId="scene-123"
      />,
    )

    expect(
      await screen.findByTestId('mock-scene-viewer'),
    ).toHaveTextContent('Scene scene-123')

    expect(screen.queryByText('Waiting for stream')).not.toBeInTheDocument()

    expect(
      container.querySelector('canvas')?.style.visibility,
    ).toBe('hidden')
  })

  it('calls connect when Start is clicked over a displayed scene', async () => {
    render(
      <VideoStage
        {...defaultProps}
        sceneId="scene-123"
      />,
    )

    expect(await screen.findByTestId('mock-scene-viewer')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Start' }))

    expect(defaultProps.connect).toHaveBeenCalledOnce()
  })

  it('keeps the connecting status and disables Start over a displayed scene', async () => {
    render(
      <VideoStage
        {...defaultProps}
        connectionStatus="connecting"
        sceneId="scene-123"
      />,
    )

    expect(await screen.findByTestId('mock-scene-viewer')).toBeInTheDocument()
    expect(screen.getByText('Connecting to backend...')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Start' })).toBeDisabled()
  })

  it('prioritizes the active WebRTC stream over a loaded scene', () => {
    const stream = {
      getTracks: vi.fn(() => []),
    } as unknown as MediaStream

    const { container } = render(
      <VideoStage
        {...defaultProps}
        stream={stream}
        connectionStatus="connected"
        sceneId="scene-123"
      />,
    )

    expect(
      screen.queryByTestId('mock-scene-viewer'),
    ).not.toBeInTheDocument()

    expect(
      container.querySelector('canvas')?.style.visibility,
    ).toBe('visible')

    expect(container.querySelector('video')?.srcObject).toBe(stream)
  })

  it('keeps Reset enabled for a reconstructed scene when disconnected', () => {
    render(
      <VideoStage
        {...defaultProps}
        sceneId="scene-123"
      />,
    )

    const resetButton = screen.getByRole('button', { name: 'Reset' })

    expect(resetButton).toBeEnabled()

    fireEvent.click(resetButton)

    expect(defaultProps.onReset).toHaveBeenCalledOnce()
    expect(defaultProps.disconnect).toHaveBeenCalledOnce()
  })
})
