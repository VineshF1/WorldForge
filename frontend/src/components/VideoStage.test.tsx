
import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import VideoStage from './VideoStage'

describe('VideoStage', () => {
  const defaultProps = {
    stream: null,
    connectionStatus: 'disconnected' as const,
    dataChannel: null,
    latency: null,
    error: null,
    seq: 4,
    connect: vi.fn(),
    disconnect: vi.fn(),
    onReset: vi.fn(),
  }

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

 
  it('sends RESET and disconnects when Reset is clicked', () => {
    const sendMock = vi.fn()

    const dataChannel = {
      readyState: 'open',
      send: sendMock,
    } as unknown as RTCDataChannel

    render(
      <VideoStage
        {...defaultProps}
        connectionStatus="connected"
        dataChannel={dataChannel}
      />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Reset' }))

    expect(sendMock).toHaveBeenCalledOnce()

    const sentMessage = JSON.parse(sendMock.mock.calls[0][0])

    expect(sentMessage).toEqual({
      type: 'action',
      action: 'RESET',
      seq: 5,
      t: expect.any(Number),
    })

    expect(defaultProps.onReset).toHaveBeenCalledOnce()
    expect(defaultProps.disconnect).toHaveBeenCalledOnce()
  })
})
