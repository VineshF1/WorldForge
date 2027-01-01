
import { act, render, screen, fireEvent } from '@testing-library/react'
import { beforeEach, describe, it, expect, vi } from 'vitest'
import { useFrameMetadata } from '../hooks/useFrameMetadata'
import type { FrameMetadata } from '../services/frames'
import VideoStage from './VideoStage'

const generatedNoticeText =
  'Generated region \u00b7 25% of viewgenerated (DiT hole refinement; unobserved regions synthesized, not ground truth)'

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
    expect(screen.getByText('Action ack')).toBeInTheDocument()
    expect(screen.getByText('Refine')).toBeInTheDocument()
    expect(screen.getByText('Elapsed')).toBeInTheDocument()
    expect(screen.getByText('Steps')).toBeInTheDocument()
    expect(screen.getByText('Sampler')).toBeInTheDocument()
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

  it('keeps generated labels and controls when telemetry is absent', () => {
    render(
      <VideoStage
        {...defaultProps}
        frameMetadata={{
          frame_index: 3,
          action: 'TURN_RIGHT',
          generated: {
            label:
              'generated (DiT hole refinement; unobserved regions synthesized, not ground truth)',
            filled: true,
            reason: 'refined',
            pixel_fraction: 0.25,
            latent_fraction: 0.3,
            detail: null,
          },
        }}
      />,
    )

    const label = screen.getByTestId('generated-label')

    expect(label).toHaveAttribute('data-state', 'generated')
    expect(label).toHaveTextContent('Generated region · 25% of view')
    expect(label).toHaveTextContent('synthesized, not ground truth')
    expect(label.textContent).toBe(generatedNoticeText)
    expect(screen.getByRole('button', { name: 'Start' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Reset' })).toBeDisabled()
    expect(screen.getByLabelText('Performance statistics')).toBeInTheDocument()
  })

  it.each([
    {
      name: 'valid telemetry',
      telemetry: { num_inference_steps: 4, refine_ms: 123.5 },
      expectedDetail: '4 steps · 123.5 ms',
    },
    {
      name: 'a null refinement duration',
      telemetry: { num_inference_steps: 4, refine_ms: null },
      expectedDetail: '4 steps',
    },
  ])(
    'shows the valid optional detail in the existing notice with $name',
    ({ telemetry, expectedDetail }) => {
      render(
        <VideoStage
          {...defaultProps}
          frameMetadata={{
            frame_index: 3,
            action: 'TURN_RIGHT',
            generated: {
              label:
                'generated (DiT hole refinement; unobserved regions synthesized, not ground truth)',
              filled: true,
              reason: 'refined',
              pixel_fraction: 0.25,
              latent_fraction: 0.3,
              detail: null,
            },
            ...telemetry,
          }}
        />,
      )

      const label = screen.getByTestId('generated-label')

      expect(label).toHaveAttribute('data-state', 'generated')
      expect(label).toHaveTextContent('Generated region \u00b7 25% of view')
      expect(label).toHaveTextContent('synthesized, not ground truth')
      expect(label.textContent).toBe(
        `${generatedNoticeText} · ${expectedDetail}`,
      )
      const startButton = screen.getByRole('button', { name: 'Start' })
      expect(startButton).toBeEnabled()
      fireEvent.click(startButton)
      expect(defaultProps.connect).toHaveBeenCalledOnce()
      expect(screen.getByRole('button', { name: 'Reset' })).toBeDisabled()
      expect(screen.getByLabelText('Performance statistics')).toBeInTheDocument()
    },
  )

  it.each([
    {
      name: 'steps without a duration',
      telemetry: { num_inference_steps: 3 },
      expectedDetail: '3 steps',
    },
    {
      name: 'duration without a step count',
      telemetry: { refine_ms: 0 },
      expectedDetail: '0 ms',
    },
    {
      name: 'absent telemetry',
      telemetry: {},
      expectedDetail: null,
    },
    {
      name: 'malformed telemetry',
      telemetry: { num_inference_steps: -1, refine_ms: 'unknown' },
      expectedDetail: null,
    },
  ])('renders $name without placeholders', ({ telemetry, expectedDetail }) => {
    render(
      <VideoStage
        {...defaultProps}
        frameMetadata={{
          frame_index: 3,
          action: 'TURN_RIGHT',
          generated: {
            label:
              'generated (DiT hole refinement; unobserved regions synthesized, not ground truth)',
            filled: true,
            reason: 'refined',
            pixel_fraction: 0.25,
            latent_fraction: 0.3,
            detail: null,
          },
          ...telemetry,
        } as unknown as FrameMetadata}
      />,
    )

    const label = screen.getByTestId('generated-label')
    const expectedText = expectedDetail
      ? `${generatedNoticeText} · ${expectedDetail}`
      : generatedNoticeText

    expect(label.textContent).toBe(expectedText)
    expect(label.textContent).not.toMatch(/(?:undefined|null|unknown|NaN)/i)
  })

  it.each([
    { name: 'ddim sampler', sampler: 'ddim' },
    { name: 'consistency sampler', sampler: 'consistency' },
    { name: 'missing sampler', sampler: undefined },
    { name: 'non-string sampler', sampler: 7 },
    { name: 'unknown sampler', sampler: 'euler' },
    { name: 'malformed sampler', sampler: { name: 'ddim' } },
  ])('never displays the $name', ({ sampler }) => {
    render(
      <VideoStage
        {...defaultProps}
        frameMetadata={{
          frame_index: 3,
          action: 'TURN_RIGHT',
          generated: {
            label:
              'generated (DiT hole refinement; unobserved regions synthesized, not ground truth)',
            filled: true,
            reason: 'refined',
            pixel_fraction: 0.25,
            latent_fraction: 0.3,
            detail: null,
          },
          num_inference_steps: 4,
          refine_ms: 123.5,
          sampler,
        } as unknown as FrameMetadata}
      />,
    )

    const label = screen.getByTestId('generated-label')

    expect(label.textContent).toBe(
      `${generatedNoticeText} · 4 steps · 123.5 ms`,
    )
    expect(label.textContent).not.toMatch(/\b(?:ddim|consistency)\b/i)
  })

  it('renders parsed channel metadata through the hook without exposing sampler', () => {
    const channel = new EventTarget()
    const ChannelVideoStage = () => (
      <VideoStage
        {...defaultProps}
        frameMetadata={useFrameMetadata(channel as RTCDataChannel)}
      />
    )

    render(<ChannelVideoStage />)

    act(() => {
      channel.dispatchEvent(
        new MessageEvent('message', {
          data: JSON.stringify({
            type: 'frame',
            frame_index: 12,
            action: 'TURN_LEFT',
            generated: {
              label:
                'generated (DiT hole refinement; unobserved regions synthesized, not ground truth)',
              filled: true,
              reason: 'refined',
              pixel_fraction: 0.25,
              latent_fraction: 0.3,
              detail: null,
            },
            num_inference_steps: 4,
            refine_ms: 123.5,
            sampler: 'consistency',
          }),
        }),
      )
    })

    const label = screen.getByTestId('generated-label')

    expect(label.textContent).toBe(
      `${generatedNoticeText} · 4 steps · 123.5 ms`,
    )
    expect(label.textContent).not.toContain('consistency')
  })

  it('shows a refinement indicator while holes are pending', () => {
    render(
      <VideoStage
        {...defaultProps}
        frameMetadata={{
          frame_index: 4,
          action: 'TURN_LEFT',
          generated: {
            label:
              'unobserved renderer region (refinement pending; observed geometry shown)',
            filled: false,
            reason: 'refining',
            pixel_fraction: 0.19,
            latent_fraction: 0.2,
            detail: null,
          },
          num_inference_steps: 4,
          refine_ms: 123.5,
        }}
      />,
    )

    const label = screen.getByTestId('generated-label')

    expect(label).toHaveAttribute('data-state', 'pending')
    expect(label).toHaveTextContent('Refining unobserved region · 19% of view')
    expect(label.textContent).not.toContain('4 steps')
    expect(label.textContent).not.toContain('123.5 ms')
  })

  it('labels unfilled holes honestly when refinement fails', () => {
    render(
      <VideoStage
        {...defaultProps}
        frameMetadata={{
          frame_index: 5,
          action: 'TURN_RIGHT',
          generated: {
            label: 'unobserved renderer region (refinement failed; not filled)',
            filled: false,
            reason: 'refinement_failed',
            pixel_fraction: 0.3,
            latent_fraction: 0.34,
            detail: 'refinement failed: boom',
          },
          num_inference_steps: 4,
          refine_ms: 123.5,
        }}
      />,
    )

    const label = screen.getByTestId('generated-label')

    expect(label).toHaveAttribute('data-state', 'unfilled')
    expect(label).toHaveTextContent('Unobserved region not filled · 30% of view')
    expect(label).toHaveTextContent('refinement failed; not filled')
    expect(label.textContent).not.toContain('4 steps')
    expect(label.textContent).not.toContain('123.5 ms')
  })

  it('hides the generated label for a photographed-only view', () => {
    render(
      <VideoStage
        {...defaultProps}
        frameMetadata={{
          frame_index: 0,
          action: 'NONE',
          generated: {
            label: 'no generated region (mask empty; observed geometry preserved)',
            filled: false,
            reason: 'mask_empty',
            pixel_fraction: 0,
            latent_fraction: 0,
            detail: null,
          },
        }}
      />,
    )

    expect(screen.queryByTestId('generated-label')).not.toBeInTheDocument()
  })
})
