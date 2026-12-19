
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import * as THREE from 'three'
import SceneViewer from './SceneViewer'

const {
  mockGetSceneDescriptor,
  mockGetSceneAssetUrl,
  mockLoad,
  mockRendererInstances,
} = vi.hoisted(() => ({
  mockGetSceneDescriptor: vi.fn(),
  mockGetSceneAssetUrl: vi.fn(),
  mockLoad: vi.fn(),
  mockRendererInstances: [] as unknown[],
}))

vi.mock('../services/scenes', () => ({
  getSceneDescriptor: mockGetSceneDescriptor,
  getSceneAssetUrl: mockGetSceneAssetUrl,
}))

vi.mock('three', async (importOriginal) => {
  const actual = await importOriginal<typeof import('three')>()

  class MockWebGLRenderer {
    domElement = document.createElement('canvas')
    setPixelRatio = vi.fn()
    setSize = vi.fn()
    render = vi.fn()
    dispose = vi.fn()
    forceContextLoss = vi.fn()

    constructor() {
      mockRendererInstances.push(this)
    }
  }

  return {
    ...actual,
    WebGLRenderer: MockWebGLRenderer,
  }
})

vi.mock('three/addons/loaders/GLTFLoader.js', () => ({
  GLTFLoader: class {
    load(...args: unknown[]) {
      mockLoad(...args)
    }
  },
}))

const descriptor = {
  scene_id: 'scene-123',
  representation: 'layered_mesh',
  ready: true,
  source: {
    width: 1920,
    height: 1080,
    sha256: 'test-hash',
  },
  camera: {
    fov_degrees: 65,
    vertical_fov_degrees: 40,
    aspect: 1920 / 1080,
    focal_px: 100,
    grid: [160, 90],
    position: [0, 0, 0] as [number, number, number],
    forward: [0, 0, -1] as [number, number, number],
    up: [0, 1, 0] as [number, number, number],
  },
  scale: {
    mode: 'relative',
    near_m: 1,
    far_m: 6,
    note: 'Relative depth.',
  },
  mesh: {
    gltf: 'scene.gltf',
    buffer: 'mesh.bin',
    texture: 'texture.png',
    vertices: 100,
    triangles: 200,
    layers: 6,
    bounds: {
      min: [-1, -1, -6],
      max: [1, 1, -1],
    },
  },
  layers: [],
  elapsed_ms: 120,
}

const succeedWith = (group: THREE.Group) => {
  mockLoad.mockImplementationOnce((_url, onLoad) => {
    ;(onLoad as (gltf: { scene: THREE.Group }) => void)({
      scene: group,
    })
  })
}

describe('SceneViewer', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockRendererInstances.length = 0

    mockGetSceneDescriptor.mockResolvedValue(descriptor)
    mockGetSceneAssetUrl.mockReturnValue(
      'http://127.0.0.1:8000/api/scenes/scene-123/scene/scene.gltf',
    )
    mockLoad.mockReset()
  })

  it('displays the loading state while the descriptor is being fetched', () => {
    mockGetSceneDescriptor.mockReturnValue(new Promise(() => {}))

    render(<SceneViewer sceneId="scene-123" />)

    expect(screen.getByRole('status')).toHaveTextContent(
      'Loading reconstructed scene...',
    )
    expect(screen.getByTestId('scene-viewer')).toHaveAttribute(
      'data-state',
      'loading',
    )
  })

  it('loads the glTF scene and displays the ready state', async () => {
    succeedWith(new THREE.Group())

    render(<SceneViewer sceneId="scene-123" />)

    await waitFor(() => {
      expect(screen.getByTestId('scene-viewer')).toHaveAttribute(
        'data-state',
        'ready',
      )
    })

    expect(mockGetSceneDescriptor).toHaveBeenCalledWith('scene-123')

    expect(mockGetSceneAssetUrl).toHaveBeenCalledWith(
      'scene-123',
      'scene.gltf',
    )

    expect(mockLoad).toHaveBeenCalledOnce()

    expect(
      screen.getByLabelText('Reconstructed 3D scene'),
    ).toBeInTheDocument()

    expect(mockRendererInstances).toHaveLength(1)
  })

  it('displays a descriptor 404 error and retries successfully', async () => {
    mockGetSceneDescriptor
      .mockRejectedValueOnce(
        new Error('Scene is not built for this scene id.'),
      )
      .mockResolvedValueOnce(descriptor)

    succeedWith(new THREE.Group())

    render(<SceneViewer sceneId="scene-123" />)

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Scene is not built for this scene id.',
    )

    fireEvent.click(screen.getByRole('button', { name: 'Retry scene' }))

    await waitFor(() => {
      expect(screen.getByTestId('scene-viewer')).toHaveAttribute(
        'data-state',
        'ready',
      )
    })

    expect(mockGetSceneDescriptor).toHaveBeenCalledTimes(2)
  })

  it('displays a glTF asset failure and retries successfully', async () => {
    mockLoad
      .mockImplementationOnce((_url, _onLoad, _progress, onError) => {
        ;(onError as (error: Error) => void)(
          new Error('Scene asset could not be loaded (404).'),
        )
      })
      .mockImplementationOnce((_url, onLoad) => {
        ;(onLoad as (gltf: { scene: THREE.Group }) => void)({
          scene: new THREE.Group(),
        })
      })

    render(<SceneViewer sceneId="scene-123" />)

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Scene asset could not be loaded (404).',
    )

    fireEvent.click(screen.getByRole('button', { name: 'Retry scene' }))

    await waitFor(() => {
      expect(screen.getByTestId('scene-viewer')).toHaveAttribute(
        'data-state',
        'ready',
      )
    })

    expect(mockLoad).toHaveBeenCalledTimes(2)
  })

    it('resizes the renderer when the browser viewport changes', async () => {
    succeedWith(new THREE.Group())

    const { unmount } = render(
      <SceneViewer sceneId="scene-123" />,
    )

    await waitFor(() => {
      expect(screen.getByTestId('scene-viewer')).toHaveAttribute(
        'data-state',
        'ready',
      )
    })

    const renderer = mockRendererInstances[0] as {
      setSize: ReturnType<typeof vi.fn>
      render: ReturnType<typeof vi.fn>
    }

    expect(renderer.setSize).toHaveBeenCalledOnce()
    expect(renderer.render).toHaveBeenCalledOnce()

    fireEvent(window, new Event('resize'))

    expect(renderer.setSize).toHaveBeenCalledTimes(2)
    expect(renderer.render).toHaveBeenCalledTimes(2)

    unmount()
  })
  it('disposes renderer, geometry, material and texture when unmounted', async () => {
    const geometry = new THREE.BufferGeometry()
    const material = new THREE.MeshBasicMaterial()
    const texture = new THREE.Texture()

    material.map = texture

    const group = new THREE.Group()
    group.add(new THREE.Mesh(geometry, material))

    const geometryDispose = vi.spyOn(geometry, 'dispose')
    const materialDispose = vi.spyOn(material, 'dispose')
    const textureDispose = vi.spyOn(texture, 'dispose')

    succeedWith(group)

    const { unmount } = render(
      <SceneViewer sceneId="scene-123" />,
    )

    await waitFor(() => {
      expect(screen.getByTestId('scene-viewer')).toHaveAttribute(
        'data-state',
        'ready',
      )
    })

    const renderer = mockRendererInstances[0] as {
      dispose: ReturnType<typeof vi.fn>
      forceContextLoss: ReturnType<typeof vi.fn>
    }

    act(() => {
      unmount()
    })

    expect(renderer.dispose).toHaveBeenCalledOnce()
    expect(renderer.forceContextLoss).toHaveBeenCalledOnce()
    expect(geometryDispose).toHaveBeenCalledOnce()
    expect(materialDispose).toHaveBeenCalledOnce()
    expect(textureDispose).toHaveBeenCalledOnce()
  })
})
