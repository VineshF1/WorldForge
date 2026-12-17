
import { useState } from 'react'
import type { ChangeEvent } from 'react'
import './App.css'
import VideoStage from './components/VideoStage'
import StageErrorBoundary from './components/StageErrorBoundary'
import { actionLabel, useKeyboardActions } from './hooks/useKeyboardActions'
import { useActionChannel } from './hooks/useActionChannel'
import { useWebRTC } from './hooks/useWebRTC'

const KEY_LEGEND = [
  { keys: 'W ↑', label: 'Forward' },
  { keys: 'S ↓', label: 'Back' },
  { keys: 'A ←', label: 'Turn left' },
  { keys: 'D →', label: 'Turn right' },
  { keys: 'E', label: 'Pick object' },
  { keys: 'Esc', label: 'Stop' },
  { keys: 'R', label: 'Reset' },
]

const MAX_PHOTO_SIZE = 15 * 1024 * 1024
const MIN_PHOTO_DIMENSION = 1024

interface SelectedPhoto {
  name: string
  sizeLabel: string
}

function formatFileSize(bytes: number) {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function App() {
  const { lastAction, seq, reset } = useKeyboardActions()

  const {
    connectionStatus,
    stream,
    dataChannel,
    latency,
    error,
    connect,
    disconnect,
  } = useWebRTC()

  const {
    lastAck,
    avgLatency,
    sendManualAction,
  } = useActionChannel(dataChannel, seq, lastAction)

  const [selectedPhoto, setSelectedPhoto] = useState<SelectedPhoto | null>(null)
  const [photoError, setPhotoError] = useState<string | null>(null)
  const [isValidatingPhoto, setIsValidatingPhoto] = useState(false)

  const handleReset = () => {
    sendManualAction('RESET', seq + 1)
    reset()
  }

  const handlePhotoChange = async (
    event: ChangeEvent<HTMLInputElement>,
  ) => {
    const input = event.currentTarget
    const file = input.files?.[0]

    setSelectedPhoto(null)
    setPhotoError(null)

    if (!file) return

    if (file.type !== 'image/jpeg' && file.type !== 'image/png') {
      setPhotoError('Choose a JPEG or PNG image.')
      input.value = ''
      return
    }

    if (file.size >= MAX_PHOTO_SIZE) {
      setPhotoError('The image must be smaller than 15 MB.')
      input.value = ''
      return
    }

    setIsValidatingPhoto(true)

    try {
      const bitmap = await createImageBitmap(file)
      const longestSide = Math.max(bitmap.width, bitmap.height)
      bitmap.close()

      if (longestSide < MIN_PHOTO_DIMENSION) {
        setPhotoError(
          'The image must be at least 1024 pixels on its longest side.',
        )
        return
      }

      setSelectedPhoto({
        name: file.name,
        sizeLabel: formatFileSize(file.size),
      })
    } catch {
      setPhotoError(
        'This image could not be read. Choose a valid JPEG or PNG file.',
      )
    } finally {
      setIsValidatingPhoto(false)
      input.value = ''
    }
  }

  const streamStatus = stream ? 'receiving' : 'waiting'

  return (
    <main className="app">
      <header className="masthead">
        <h1
          className="wordmark"
          aria-label="WorldForge - Action-Conditioned World Model"
        >
          <span>WorldForge -</span>
          <span className="wordmark-sub">
            {' '}Action-Conditioned World Model
          </span>
        </h1>

        <p className="connection" data-state={connectionStatus}>
          <span className="connection-dot" aria-hidden="true" />
          {connectionStatus}
        </p>
      </header>

      <div className="layout">
        <StageErrorBoundary>
          <VideoStage
            stream={stream}
            connectionStatus={connectionStatus}
            latency={avgLatency ?? latency}
            error={error}
            currentAction={lastAction}
            connect={connect}
            disconnect={disconnect}
            onReset={handleReset}
          />
        </StageErrorBoundary>

        <aside className="rail">
          <section className="readout">
            <p className="readout-label">Current action</p>
            <p
              className="action"
              data-active={lastAction !== 'NONE'}
              aria-live="polite"
            >
              {actionLabel(lastAction)}
            </p>
          </section>

          <dl className="status" aria-label="Stream status">
            <div className="status-row">
              <dt>Sequence</dt>
              <dd>{seq}</dd>
            </div>

            <div className="status-row">
              <dt>Last acknowledgement</dt>
              <dd>
                {lastAck === null
                  ? 'waiting'
                  : lastAck.accepted
                    ? 'accepted'
                    : `rejected: ${lastAck.error || 'unknown error'}`}
              </dd>
            </div>

            <div className="status-row">
              <dt>Stream</dt>
              <dd>{streamStatus}</dd>
            </div>
          </dl>

          <dl className="legend" aria-label="Keyboard controls">
            {KEY_LEGEND.map(({ keys, label }) => (
              <div className="legend-item" key={label}>
                <dt>
                  <kbd>{keys}</kbd>
                </dt>
                <dd>{label}</dd>
              </div>
            ))}
          </dl>

          <section className="photo-upload" aria-labelledby="photo-upload-title">
            <h2 id="photo-upload-title">Build from a photo</h2>

            <p className="photo-upload-description">
              Select one room photo to prepare a local scene.
            </p>

            <label className="photo-file-label" htmlFor="photo-file">
              Choose JPEG or PNG
            </label>

            <input
              id="photo-file"
              className="photo-file-input"
              type="file"
              accept="image/jpeg,image/png"
              onChange={(event) => void handlePhotoChange(event)}
              aria-describedby="photo-requirements photo-privacy"
            />

            {isValidatingPhoto && (
              <p className="photo-status" role="status">
                Checking image...
              </p>
            )}

            {selectedPhoto && (
              <p className="photo-status" role="status">
                Selected: {selectedPhoto.name} ({selectedPhoto.sizeLabel})
              </p>
            )}

            {photoError && (
              <p className="photo-error" role="alert">
                {photoError}
              </p>
            )}

            <div id="photo-requirements" className="photo-requirements">
              <p>For a usable room reconstruction:</p>
              <ul>
                <li>Use the main rear camera, not ultrawide.</li>
                <li>Hold the camera level at chest or eye height.</li>
                <li>Aim for a 60–90° horizontal field of view.</li>
                <li>Show a corner with the floor and two walls.</li>
                <li>Use even lighting and avoid motion blur.</li>
                <li>Exclude people, pets, and mirrors.</li>
                <li>Image must be at least 1024 px on its longest side.</li>
                <li>Keep the file under 15 MB.</li>
              </ul>
            </div>

            <p id="photo-privacy" className="photo-privacy">
              Privacy: photos stay on this machine. They are not uploaded or
              logged during this step.
            </p>
          </section>
        </aside>
      </div>
    </main>
  )
}

export default App
