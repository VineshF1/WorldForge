
import { act, render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import App from './App'

const { mockDataChannel, mockUploadScene, mockDeleteScene, mockConnect, mockDisconnect, rtc } =
  vi.hoisted(() => {
    const listeners = new Map<string, Set<EventListener>>()

    return {
      mockDataChannel: {
        readyState: 'open',
        send: vi.fn(),
        addEventListener: vi.fn((type: string, listener: EventListener) => {
          const handlers = listeners.get(type) ?? new Set<EventListener>()
          handlers.add(listener)
          listeners.set(type, handlers)
        }),
        removeEventListener: vi.fn((type: string, listener: EventListener) => {
          listeners.get(type)?.delete(listener)
        }),
        emit(type: string, event: Event) {
          listeners.get(type)?.forEach((listener) => listener(event))
        },
      },
      mockUploadScene: vi.fn(),
      mockDeleteScene: vi.fn().mockResolvedValue(undefined),
      mockConnect: vi.fn(),
      mockDisconnect: vi.fn(),
      rtc: { status: 'disconnected' as 'connected' | 'disconnected' | 'failed' | 'connecting', stream: null as MediaStream | null },
    }
  })

vi.mock('./services/scenes', () => ({
  uploadScene: mockUploadScene,
  deleteScene: mockDeleteScene,
}))

vi.mock('./components/SceneViewer', () => ({
  default: ({ sceneId }: { sceneId: string }) => <div data-testid="scene-viewer">{sceneId}</div>,
}))

vi.mock('./hooks/useWebRTC', () => ({
  useWebRTC: () => ({
    connectionStatus: rtc.status,
    stream: rtc.stream,
    latency: null,
    error: null,
    disconnect: mockDisconnect,
    connect: mockConnect,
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

const createTestImage = (
  name: string,
  type: string,
  width: number,
  height: number,
) => {
  const file = new File(['synthetic image data'], name, { type })

  Object.defineProperty(file, 'size', {
    configurable: true,
    value: 1024,
  })

  return {
    file,
    bitmap: {
      width,
      height,
      close: vi.fn(),
    },
  }
}

const selectValidPhoto = async () => {
  const { file, bitmap } = createTestImage(
    'upload-room.jpg',
    'image/jpeg',
    1920,
    1080,
  )

  vi.mocked(createImageBitmap).mockResolvedValue(
    bitmap as ImageBitmap,
  )

  fireEvent.change(screen.getByLabelText('Choose JPEG or PNG'), {
    target: { files: [file] },
  })

  await waitFor(() => {
    expect(screen.getByText(/Selected: upload-room\.jpg/)).toBeInTheDocument()
  })

  return file
}

describe('WorldForge Dashboard', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.stubGlobal('createImageBitmap', vi.fn())
  })

  it('renders the required WorldForge heading', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', {
        name: 'WorldForge - Action-Conditioned World Model',
      }),
    ).toBeInTheDocument()
  })

  it('renders the observed and imagined comparison panes', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', { name: 'Ground Truth' }),
    ).toBeInTheDocument()
    expect(
      screen.getByText('Observed geometry / reconstruction'),
    ).toBeInTheDocument()
    expect(
      screen.getByRole('heading', { name: 'Imagined World' }),
    ).toBeInTheDocument()
    expect(screen.getByText('Observed fixture unavailable')).toBeInTheDocument()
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

    expect(container.querySelector('.connection')).toHaveTextContent(
      'connected',
    )

    expect(screen.getByText('FPS')).toBeInTheDocument()
    expect(screen.getByText('Action ack')).toBeInTheDocument()
    expect(screen.getByText('Refine')).toBeInTheDocument()
    expect(screen.getByText('Elapsed')).toBeInTheDocument()
    expect(screen.getByText('Steps')).toBeInTheDocument()
    expect(screen.getByText('Sampler')).toBeInTheDocument()
    expect(screen.getByText('Connection')).toBeInTheDocument()
    expect(screen.getByText('Frames')).toBeInTheDocument()
  })

  it('sends RESET over the DataChannel when Reset is clicked', () => {
    rtc.status = 'connected'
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

describe('Photo upload form', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.stubGlobal('createImageBitmap', vi.fn())
    mockUploadScene.mockReset()
    mockDeleteScene.mockReset().mockResolvedValue(undefined)
    rtc.status = 'disconnected'
    rtc.stream = null
  })

  it('renders the photo upload form and privacy statement', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', { name: 'Build from a photo' }),
    ).toBeInTheDocument()

    expect(
      screen.getByText(
        /photos remain on this machine until you explicitly upload them\. Uploaded photos are stored locally by the backend and are not logged/i,
      ),
    ).toBeInTheDocument()

    expect(
      screen.getByText(
        /areas beyond it are approximate\. interactions have no physics or persistent object state/i,
      ),
    ).toBeInTheDocument()
  })

  it('accepts a valid JPEG and displays its local name and size', async () => {
    const { file, bitmap } = createTestImage(
      'living-room.jpg',
      'image/jpeg',
      1920,
      1080,
    )

    vi.mocked(createImageBitmap).mockResolvedValue(
      bitmap as ImageBitmap,
    )

    render(<App />)

    fireEvent.change(screen.getByLabelText('Choose JPEG or PNG'), {
      target: { files: [file] },
    })

    await waitFor(() => {
      expect(
        screen.getByText(/living-room\.jpg \(0\.00 MB\)/),
      ).toBeInTheDocument()
    })

    expect(bitmap.close).toHaveBeenCalledOnce()
  })

  it('accepts a valid PNG', async () => {
    const { file, bitmap } = createTestImage(
      'room.png',
      'image/png',
      1024,
      768,
    )

    vi.mocked(createImageBitmap).mockResolvedValue(
      bitmap as ImageBitmap,
    )

    render(<App />)

    fireEvent.change(screen.getByLabelText('Choose JPEG or PNG'), {
      target: { files: [file] },
    })

    await waitFor(() => {
      expect(screen.getByText(/room\.png/)).toBeInTheDocument()
    })
  })

  it('rejects unsupported file types', () => {
    const file = new File(['synthetic data'], 'room.gif', {
      type: 'image/gif',
    })

    render(<App />)

    fireEvent.change(screen.getByLabelText('Choose JPEG or PNG'), {
      target: { files: [file] },
    })

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Choose a JPEG or PNG image.',
    )

    expect(createImageBitmap).not.toHaveBeenCalled()
  })

  it('rejects files that are 15 MB or larger', () => {
    const file = new File(['synthetic data'], 'large-room.jpg', {
      type: 'image/jpeg',
    })

    Object.defineProperty(file, 'size', {
      configurable: true,
      value: 15 * 1024 * 1024,
    })

    render(<App />)

    fireEvent.change(screen.getByLabelText('Choose JPEG or PNG'), {
      target: { files: [file] },
    })

    expect(screen.getByRole('alert')).toHaveTextContent(
      'The image must be smaller than 15 MB.',
    )

    expect(createImageBitmap).not.toHaveBeenCalled()
  })

  it('rejects images smaller than 1024 pixels on the longest side', async () => {
    const { file, bitmap } = createTestImage(
      'small-room.jpg',
      'image/jpeg',
      800,
      600,
    )

    vi.mocked(createImageBitmap).mockResolvedValue(
      bitmap as ImageBitmap,
    )

    render(<App />)

    fireEvent.change(screen.getByLabelText('Choose JPEG or PNG'), {
      target: { files: [file] },
    })

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(
        'at least 1024 pixels on its longest side',
      )
    })

    expect(bitmap.close).toHaveBeenCalledOnce()
  })

  it('does not expose image contents in the rendered UI', async () => {
    const { file, bitmap } = createTestImage(
      'private-room.png',
      'image/png',
      1600,
      1200,
    )

    vi.mocked(createImageBitmap).mockResolvedValue(
      bitmap as ImageBitmap,
    )

    render(<App />)

    fireEvent.change(screen.getByLabelText('Choose JPEG or PNG'), {
      target: { files: [file] },
    })

    await waitFor(() => {
      expect(screen.getByText(/private-room\.png/)).toBeInTheDocument()
    })

    expect(
      screen.queryByText(/synthetic image data/),
    ).not.toBeInTheDocument()
  })

  it('keeps the existing dashboard controls and status intact', () => {
    render(<App />)

    expect(screen.getByText('NONE')).toBeInTheDocument()
    expect(screen.getByText('Sequence')).toBeInTheDocument()
    expect(screen.getByText('Last acknowledgement')).toBeInTheDocument()
    expect(screen.getByText('Stream')).toBeInTheDocument()

    expect(
      screen.getByRole('button', { name: 'Reset' }),
    ).toBeInTheDocument()
  })

  it('uploads a valid photo and displays the returned scene details', async () => {
    mockUploadScene.mockResolvedValue({
      scene_id: 'scene-test-123',
      width: 1920,
      height: 1080,
      warnings: [],
    })

    render(<App />)

    const file = await selectValidPhoto()

    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))

    expect(mockUploadScene).toHaveBeenCalledWith(file)

    expect(
      await screen.findByText('Scene ID: scene-test-123'),
    ).toBeInTheDocument()

    expect(
      screen.getByText('Dimensions: 1920 × 1080'),
    ).toBeInTheDocument()

    expect(
      screen.getByText('Photo uploaded successfully.'),
    ).toBeInTheDocument()
  })

  it('displays upload progress and disables the upload button while uploading', async () => {
    let finishUpload!: () => void

    mockUploadScene.mockImplementation(
      () =>
        new Promise((resolve) => {
          finishUpload = () =>
            resolve({
              scene_id: 'scene-pending-test',
              width: 1920,
              height: 1080,
              warnings: [],
            })
        }),
    )

    render(<App />)

    await selectValidPhoto()

    const uploadButton = screen.getByRole('button', {
      name: 'Upload photo',
    })

    fireEvent.click(uploadButton)

    expect(uploadButton).toBeDisabled()

    expect(
      screen.getByText('Uploading and preparing scene...'),
    ).toBeInTheDocument()

    finishUpload()

    await waitFor(() => {
      expect(uploadButton).toBeEnabled()
    })

    expect(
      screen.getByText('Scene ID: scene-pending-test'),
    ).toBeInTheDocument()
  })

  it('displays the backend validation error when upload fails', async () => {
    mockUploadScene.mockRejectedValue(
      new Error('Photo is too small for reconstruction.'),
    )

    render(<App />)

    await selectValidPhoto()

    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Photo is too small for reconstruction.',
    )

    expect(
      screen.getByRole('button', { name: 'Upload photo' }),
    ).toBeEnabled()
  })

  it('displays the network error when the upload request cannot connect', async () => {
    mockUploadScene.mockRejectedValue(
      new TypeError('Failed to fetch'),
    )

    render(<App />)

    await selectValidPhoto()

    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Failed to fetch',
    )
  })

  it('connects to the walkthrough stream after a successful upload', async () => {
    mockUploadScene.mockResolvedValue({
      scene_id: 'scene-auto-connect',
      width: 1920,
      height: 1080,
      warnings: [],
    })

    render(<App />)

    await selectValidPhoto()

    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))

    expect(
      await screen.findByText('Scene ID: scene-auto-connect'),
    ).toBeInTheDocument()

    expect(mockDisconnect).toHaveBeenCalled()
    expect(mockConnect).toHaveBeenCalledOnce()
  })

  it('does not connect to the walkthrough when the upload fails', async () => {
    mockUploadScene.mockRejectedValue(
      new Error('Photo is too small for reconstruction.'),
    )

    render(<App />)

    await selectValidPhoto()

    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Photo is too small for reconstruction.',
    )
    expect(mockConnect).not.toHaveBeenCalled()
  })

  it('shows the generated-region label from stream frame metadata', async () => {
    mockUploadScene.mockResolvedValue({
      scene_id: 'scene-metadata',
      width: 1920,
      height: 1080,
      warnings: [],
    })

    render(<App />)

    await selectValidPhoto()

    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))

    await screen.findByText('Scene ID: scene-metadata')

    act(() => {
      mockDataChannel.emit(
        'message',
        new MessageEvent('message', {
          data: JSON.stringify({
            type: 'frame',
            frame_index: 9,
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
          }),
        }),
      )
    })

    expect(
      screen.getByTestId('generated-label'),
    ).toHaveTextContent('Generated region · 25% of view')
  })

  it.each([
    { name: 'telemetry is absent', telemetry: {}, expectedDetail: null },
    {
      name: 'valid telemetry is present',
      telemetry: { num_inference_steps: 4, refine_ms: 123.5 },
      expectedDetail: '4 steps · 123.5 ms',
    },
    {
      name: 'refine_ms is null',
      telemetry: { num_inference_steps: 4, refine_ms: null },
      expectedDetail: '4 steps',
    },
    {
      name: 'optional telemetry is malformed',
      telemetry: { num_inference_steps: -2, refine_ms: 'slow' },
      expectedDetail: null,
    },
  ])('preserves the live generated label and controls when $name', ({
    telemetry,
    expectedDetail,
  }) => {
    render(<App />)

    act(() => {
      mockDataChannel.emit(
        'message',
        new MessageEvent('message', {
          data: JSON.stringify({
            type: 'frame',
            frame_index: 10,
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
          }),
        }),
      )
    })

    const label = screen.getByTestId('generated-label')

    expect(label).toHaveAttribute('data-state', 'generated')
    expect(label).toHaveTextContent('Generated region · 25% of view')
    expect(label).toHaveTextContent('synthesized, not ground truth')
    expect(label.querySelector('.generated-label-detail')?.textContent).toBe(
      expectedDetail
        ? `generated (DiT hole refinement; unobserved regions synthesized, not ground truth) · ${expectedDetail}`
        : 'generated (DiT hole refinement; unobserved regions synthesized, not ground truth)',
    )
    expect(screen.getByText('NONE')).toBeInTheDocument()
    expect(screen.getByText('Sequence')).toBeInTheDocument()
    expect(screen.getByText('Stream')).toBeInTheDocument()
    const startButton = screen.getByRole('button', { name: 'Start' })
    expect(startButton).toBeEnabled()
    fireEvent.click(startButton)
    expect(mockConnect).toHaveBeenCalledOnce()
    expect(screen.getByRole('button', { name: 'Reset' })).toBeDisabled()
  })

  it('uses the fallback message for an unexpected upload failure', async () => {
    mockUploadScene.mockRejectedValue('unexpected upload failure')

    render(<App />)

    await selectValidPhoto()

    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Photo upload failed. Please try again.',
    )
  })

  it('keeps the scene fallback and retry after an initial connection failure', async () => {
    mockUploadScene.mockResolvedValue({ scene_id: 'scene-retry', width: 1920, height: 1080, warnings: [] })
    mockConnect.mockImplementationOnce(() => {
      rtc.status = 'failed'
      return Promise.resolve()
    })
    render(<App />)
    await selectValidPhoto()
    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))
    expect(await screen.findByText('Scene ID: scene-retry')).toBeInTheDocument()
    expect(await screen.findByTestId('scene-viewer')).toHaveTextContent('scene-retry')
    expect(screen.getByRole('button', { name: 'Start' })).toBeEnabled()
    expect(mockDeleteScene).not.toHaveBeenCalled()
  })

  it('clears an established scene on disconnect without deleting it again', async () => {
    mockUploadScene.mockResolvedValue({ scene_id: 'scene-live', width: 1920, height: 1080, warnings: [] })
    const view = render(<App />)
    await selectValidPhoto()
    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))
    expect(await screen.findByText('Scene ID: scene-live')).toBeInTheDocument()
    expect(await screen.findByTestId('scene-viewer')).toBeInTheDocument()
    rtc.status = 'connected'
    rtc.stream = { getTracks: vi.fn(() => []) } as unknown as MediaStream
    view.rerender(<App />)
    rtc.status = 'disconnected'
    view.rerender(<App />)
    await waitFor(() => expect(screen.queryByText('Scene ID: scene-live')).not.toBeInTheDocument())
    expect(screen.queryByTestId('scene-viewer')).not.toBeInTheDocument()
    expect(mockDeleteScene).not.toHaveBeenCalled()
  })

  it('deletes an abandoned scene on reset', async () => {
    rtc.status = 'failed'
    mockUploadScene.mockResolvedValue({ scene_id: 'scene-abandoned', width: 1920, height: 1080, warnings: [] })
    render(<App />)
    await selectValidPhoto()
    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))
    await screen.findByText('Scene ID: scene-abandoned')
    fireEvent.click(screen.getByRole('button', { name: 'Reset' }))
    await waitFor(() => expect(mockDeleteScene).toHaveBeenCalledWith('scene-abandoned'))
  })

  it('deletes the old abandoned scene before starting a replacement upload', async () => {
    rtc.status = 'failed'
    mockUploadScene
      .mockResolvedValueOnce({ scene_id: 'scene-old', width: 1920, height: 1080, warnings: [] })
      .mockResolvedValueOnce({ scene_id: 'scene-new', width: 1920, height: 1080, warnings: [] })
    render(<App />)
    await selectValidPhoto()
    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))
    await screen.findByText('Scene ID: scene-old')
    const { file, bitmap } = createTestImage('replacement.jpg', 'image/jpeg', 1920, 1080)
    vi.mocked(createImageBitmap).mockResolvedValue(bitmap as ImageBitmap)
    fireEvent.change(screen.getByLabelText('Choose JPEG or PNG'), { target: { files: [file] } })
    await screen.findByText(/Selected: replacement\.jpg/)
    expect(mockDeleteScene).toHaveBeenCalledWith('scene-old')
    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))
    expect(await screen.findByText('Scene ID: scene-new')).toBeInTheDocument()
  })

  it('relies on backend disconnect cleanup when uploading over an established scene', async () => {
    mockUploadScene
      .mockResolvedValueOnce({ scene_id: 'scene-established-old', width: 1920, height: 1080, warnings: [] })
      .mockResolvedValueOnce({ scene_id: 'scene-established-new', width: 1920, height: 1080, warnings: [] })
    const view = render(<App />)
    await selectValidPhoto()
    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))
    await screen.findByText('Scene ID: scene-established-old')
    rtc.status = 'connected'
    view.rerender(<App />)

    const { file, bitmap } = createTestImage('next-room.jpg', 'image/jpeg', 1920, 1080)
    vi.mocked(createImageBitmap).mockResolvedValue(bitmap as ImageBitmap)
    fireEvent.change(screen.getByLabelText('Choose JPEG or PNG'), { target: { files: [file] } })
    await screen.findByText(/Selected: next-room\.jpg/)
    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))

    expect(await screen.findByText('Scene ID: scene-established-new')).toBeInTheDocument()
    expect(mockDisconnect).toHaveBeenCalled()
    expect(mockDeleteScene).not.toHaveBeenCalled()
  })

  it('waits for abandoned-scene DELETE to finish before starting replacement upload', async () => {
    let finishDelete!: () => void
    mockDeleteScene.mockImplementationOnce(() => new Promise<void>((resolve) => {
      finishDelete = resolve
    }))
    mockUploadScene
      .mockResolvedValueOnce({ scene_id: 'scene-wait-old', width: 1920, height: 1080, warnings: [] })
      .mockResolvedValueOnce({ scene_id: 'scene-wait-new', width: 1920, height: 1080, warnings: [] })
    render(<App />)
    await selectValidPhoto()
    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))
    await screen.findByText('Scene ID: scene-wait-old')

    const { file, bitmap } = createTestImage('wait-room.jpg', 'image/jpeg', 1920, 1080)
    vi.mocked(createImageBitmap).mockResolvedValue(bitmap as ImageBitmap)
    fireEvent.change(screen.getByLabelText('Choose JPEG or PNG'), { target: { files: [file] } })
    await waitFor(() => expect(mockDeleteScene).toHaveBeenCalledWith('scene-wait-old'))
    expect(mockUploadScene).toHaveBeenCalledTimes(1)

    finishDelete()
    await screen.findByText(/Selected: wait-room\.jpg/)
    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))
    expect(await screen.findByText('Scene ID: scene-wait-new')).toBeInTheDocument()
    expect(mockUploadScene).toHaveBeenCalledTimes(2)
  })

  it('coalesces concurrent cleanup attempts for the same scene', async () => {
    let finishDelete!: () => void
    mockDeleteScene.mockImplementationOnce(() => new Promise<void>((resolve) => {
      finishDelete = resolve
    }))
    mockUploadScene
      .mockResolvedValueOnce({ scene_id: 'scene-coalesced', width: 1920, height: 1080, warnings: [] })
      .mockResolvedValueOnce({ scene_id: 'scene-after-cleanup', width: 1920, height: 1080, warnings: [] })
    render(<App />)
    await selectValidPhoto()
    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))
    await screen.findByText('Scene ID: scene-coalesced')

    const { file, bitmap } = createTestImage('replacement-a.jpg', 'image/jpeg', 1920, 1080)
    vi.mocked(createImageBitmap).mockResolvedValue(bitmap as ImageBitmap)
    fireEvent.change(screen.getByLabelText('Choose JPEG or PNG'), { target: { files: [file] } })
    await waitFor(() => expect(mockDeleteScene).toHaveBeenCalledTimes(1))
    finishDelete()
    await screen.findByText(/Selected: replacement-a\.jpg/)
    fireEvent.click(screen.getByRole('button', { name: 'Upload photo' }))
    expect(await screen.findByText('Scene ID: scene-after-cleanup')).toBeInTheDocument()
    expect(mockDeleteScene).toHaveBeenCalledTimes(1)
  })
})
