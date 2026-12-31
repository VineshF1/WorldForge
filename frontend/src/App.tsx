
import { useEffect, useRef, useState } from 'react'
import type { ChangeEvent } from 'react'
import './App.css'
import ComparisonStage from './components/ComparisonStage'
import VideoStage from './components/VideoStage'
import StageErrorBoundary from './components/StageErrorBoundary'
import { actionLabel, useKeyboardActions } from './hooks/useKeyboardActions'
import { useActionChannel } from './hooks/useActionChannel'
import { useFrameMetadata } from './hooks/useFrameMetadata'
import { useWebRTC } from './hooks/useWebRTC'
import { deleteScene, uploadScene } from './services/scenes'
import type { SceneResponse } from './services/scenes'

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
  file: File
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
  const frameMetadata = useFrameMetadata(dataChannel)

  const [selectedPhoto, setSelectedPhoto] = useState<SelectedPhoto | null>(null)
  const [photoError, setPhotoError] = useState<string | null>(null)
  const [isValidatingPhoto, setIsValidatingPhoto] = useState(false)
  const [isUploadingPhoto, setIsUploadingPhoto] = useState(false)
  const [scene, setScene] = useState<SceneResponse | null>(null)
  const establishedSceneId = useRef<string | null>(null)
  const sceneRef = useRef<SceneResponse | null>(null)
  const cleanupInFlight = useRef(new Map<string, Promise<void>>())

  const updateScene = (next: SceneResponse | null) => {
    sceneRef.current = next
    setScene(next)
  }

  const cleanupAbandonedScene = (sceneId: string) => {
    if (establishedSceneId.current === sceneId) return Promise.resolve()
    const existing = cleanupInFlight.current.get(sceneId)
    if (existing) return existing
    const cleanup = deleteScene(sceneId)
      .catch((cause: unknown) => {
        setPhotoError(
          cause instanceof Error ? cause.message : 'Scene cleanup failed.',
        )
      })
      .finally(() => cleanupInFlight.current.delete(sceneId))
    cleanupInFlight.current.set(sceneId, cleanup)
    return cleanup
  }

  useEffect(() => {
    if (!scene) return
    if (connectionStatus === 'disconnected' || connectionStatus === 'failed') {
      if (establishedSceneId.current === scene.scene_id) {
        establishedSceneId.current = null
        updateScene(null)
      }
      return
    }
    if (connectionStatus === 'connected' || stream) {
      establishedSceneId.current = scene.scene_id
    }
  }, [connectionStatus, stream, scene])

  const handleReset = () => {
    const oldScene = sceneRef.current
    const wasEstablished = oldScene !== null &&
      establishedSceneId.current === oldScene.scene_id
    sendManualAction('RESET', seq + 1)
    reset()
    establishedSceneId.current = null
    updateScene(null)
    if (oldScene && !wasEstablished) {
      void cleanupAbandonedScene(oldScene.scene_id)
    }
  }

  const handlePhotoChange = async (
    event: ChangeEvent<HTMLInputElement>,
  ) => {
    const input = event.currentTarget
    const file = input.files?.[0]

    setSelectedPhoto(null)
    const oldScene = sceneRef.current
    const wasEstablished = oldScene !== null &&
      establishedSceneId.current === oldScene.scene_id
    establishedSceneId.current = null
    updateScene(null)
    setPhotoError(null)

    if (oldScene && !wasEstablished) await cleanupAbandonedScene(oldScene.scene_id)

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
        file,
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

  const handlePhotoUpload = async () => {
    if (!selectedPhoto || isUploadingPhoto) return

    const oldScene = sceneRef.current
    const wasEstablished = oldScene !== null &&
      establishedSceneId.current === oldScene.scene_id
    disconnect()
    setIsUploadingPhoto(true)
    setPhotoError(null)
    establishedSceneId.current = null
    updateScene(null)
    if (oldScene && !wasEstablished) {
      await cleanupAbandonedScene(oldScene.scene_id)
    }

    try {
      const result = await uploadScene(selectedPhoto.file)
      establishedSceneId.current = null
      updateScene(result)
      // The upload made this the backend's active scene; enter the WebRTC
      // walkthrough right away. Three.js stays the fallback if it fails.
      void connect()
    } catch (error) {
      setPhotoError(
        error instanceof Error
          ? error.message
          : 'Photo upload failed. Please try again.',
      )
    } finally {
      setIsUploadingPhoto(false)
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
          <ComparisonStage
            imaginedWorld={
              <VideoStage
                stream={stream}
                connectionStatus={connectionStatus}
                latency={avgLatency ?? latency}
                error={error}
                currentAction={lastAction}
                connect={connect}
                disconnect={disconnect}
                onReset={handleReset}
                sceneId={scene?.scene_id ?? null}
                frameMetadata={frameMetadata}
              />
            }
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

            {selectedPhoto && (
              <button
                type="button"
                onClick={() => void handlePhotoUpload()}
                disabled={isUploadingPhoto || isValidatingPhoto}
              >
                {isUploadingPhoto ? 'Uploading photo...' : 'Upload photo'}
              </button>
            )}

            {isUploadingPhoto && (
              <p className="photo-status" role="status">
                Uploading and preparing scene...
              </p>
            )}

            {scene && (
              <div className="photo-status" role="status">
                <p>Photo uploaded successfully.</p>
                <p>Scene ID: {scene.scene_id}</p>
                <p>Dimensions: {scene.width} × {scene.height}</p>
                {scene.warnings.map((warning, index) => (
                  <p key={`${index}-${warning}`}>{warning}</p>
                ))}
              </div>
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
              Privacy: photos remain on this machine until you explicitly
              upload them. Uploaded photos are stored locally by the backend
              and are not logged.
            </p>

            <p className="simulation-limitations">
              A single-photo scene only estimates geometry from that view;
              areas beyond it are approximate. Interactions have no physics or
              persistent object state.
            </p>
          </section>
        </aside>
      </div>
    </main>
  )
}

export default App
