
import { useCallback, useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import {
  getSceneAssetUrl,
  getSceneDescriptor,
} from '../services/scenes'

type ViewerStatus = 'loading' | 'ready' | 'error'

function disposeScene(root: THREE.Object3D) {
  root.traverse((object) => {
    const mesh = object as THREE.Mesh

    mesh.geometry?.dispose()

    const materials = mesh.material
      ? Array.isArray(mesh.material)
        ? mesh.material
        : [mesh.material]
      : []

    for (const material of materials) {
      for (const value of Object.values(material)) {
        if (value instanceof THREE.Texture) {
          value.dispose()
        }
      }

      material.dispose()
    }
  })
}

interface SceneViewerProps {
  sceneId: string
}

function SceneViewer({ sceneId }: SceneViewerProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const [status, setStatus] = useState<ViewerStatus>('loading')
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  const retry = useCallback(() => {
    setAttempt((current) => current + 1)
  }, [])

  useEffect(() => {
    let cancelled = false
    let renderer: THREE.WebGLRenderer | null = null
    let sceneRoot: THREE.Scene | null = null
    let loadedScene: THREE.Group | null = null
    let camera: THREE.PerspectiveCamera | null = null
    let resizeHandler: (() => void) | null = null

    const cleanup = () => {
      if (resizeHandler) {
        window.removeEventListener('resize', resizeHandler)
        resizeHandler = null
      }

      if (loadedScene) {
        disposeScene(loadedScene)
        loadedScene = null
      }

      if (renderer) {
        renderer.dispose()
        renderer.forceContextLoss()
        renderer.domElement.remove()
        renderer = null
      }
    }

    setStatus('loading')
    setError(null)

    const loadScene = async () => {
      try {
        const descriptor = await getSceneDescriptor(sceneId)

        if (!descriptor.ready) {
          throw new Error('The reconstructed scene is not ready yet.')
        }

        if (cancelled || !containerRef.current) return

        const container = containerRef.current
        const bounds = container.getBoundingClientRect()

        const width = Math.max(
          1,
          Math.round(bounds.width || container.clientWidth || 640),
        )
        const height = Math.max(
          1,
          Math.round(bounds.height || container.clientHeight || 480),
        )

        renderer = new THREE.WebGLRenderer({
          antialias: true,
          alpha: true,
        })

        renderer.setPixelRatio(
          Math.min(window.devicePixelRatio || 1, 2),
        )
        renderer.setSize(width, height, false)
        renderer.domElement.className = 'scene-viewer-canvas'
        renderer.domElement.setAttribute(
          'aria-label',
          'Reconstructed 3D scene',
        )

        container.appendChild(renderer.domElement)

        sceneRoot = new THREE.Scene()

        const ambientLight = new THREE.HemisphereLight(
          0xffffff,
          0x666666,
          1.4,
        )
        sceneRoot.add(ambientLight)

        const directionalLight = new THREE.DirectionalLight(
          0xffffff,
          1.2,
        )
        directionalLight.position.set(0, 2, 3)
        sceneRoot.add(directionalLight)

        camera = new THREE.PerspectiveCamera(
          descriptor.camera.vertical_fov_degrees,
          width / height,
          0.01,
          Math.max(descriptor.scale.far_m + 1, 10),
        )

        camera.position.set(...descriptor.camera.position)
        camera.up.set(...descriptor.camera.up)

        const forward = new THREE.Vector3(
          ...descriptor.camera.forward,
        )

        camera.lookAt(camera.position.clone().add(forward))

        resizeHandler = () => {
          if (!renderer || !camera || !sceneRoot || !containerRef.current) {
            return
          }

          const resizedBounds =
            containerRef.current.getBoundingClientRect()

          const resizedWidth = Math.max(
            1,
            Math.round(resizedBounds.width),
          )
          const resizedHeight = Math.max(
            1,
            Math.round(resizedBounds.height),
          )

          camera.aspect = resizedWidth / resizedHeight
          camera.updateProjectionMatrix()

          renderer.setPixelRatio(
            Math.min(window.devicePixelRatio || 1, 2),
          )
          renderer.setSize(
            resizedWidth,
            resizedHeight,
            false,
          )

          renderer.render(sceneRoot, camera)
        }

        window.addEventListener('resize', resizeHandler)

        const loader = new GLTFLoader()

        loader.load(
          getSceneAssetUrl(sceneId, 'scene.gltf'),
          (gltf) => {
            if (cancelled) {
              disposeScene(gltf.scene)
              return
            }

            loadedScene = gltf.scene
            sceneRoot?.add(gltf.scene)

            if (sceneRoot && camera && renderer) {
              renderer.render(sceneRoot, camera)
            }

            setStatus('ready')
          },
          undefined,
          (loadError: unknown) => {
            if (cancelled) return

            cleanup()

            setError(
              loadError instanceof Error
                ? loadError.message
                : 'Unable to load the reconstructed scene.',
            )
            setStatus('error')
          },
        )
      } catch (loadError) {
        if (cancelled) return

        cleanup()

        setError(
          loadError instanceof Error
            ? loadError.message
            : 'Unable to load the reconstructed scene.',
        )
        setStatus('error')
      }
    }

    void loadScene()

    return () => {
      cancelled = true
      cleanup()
    }
  }, [sceneId, attempt])

  return (
    <div
      ref={containerRef}
      className="scene-viewer"
      data-testid="scene-viewer"
      data-state={status}
    >
      {status === 'loading' && (
        <p className="stage-placeholder" role="status">
          Loading reconstructed scene...
        </p>
      )}

      {status === 'error' && (
        <div className="scene-viewer-error">
          <p role="alert">{error}</p>

          <button type="button" onClick={retry}>
            Retry scene
          </button>
        </div>
      )}
    </div>
  )
}

export default SceneViewer
