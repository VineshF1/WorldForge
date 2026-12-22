
import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  getSceneAssetUrl,
  getSceneDescriptor,
  deleteScene,
  uploadScene,
} from './scenes'

describe('scenes service', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('uploads a photo using the backend multipart contract', async () => {
    const photo = new File(['synthetic image data'], 'room.jpg', {
      type: 'image/jpeg',
    })

    const scene = {
      scene_id: 'scene-123',
      width: 1920,
      height: 1080,
      warnings: [],
    }

    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: vi.fn().mockResolvedValue(scene),
    })

    vi.stubGlobal('fetch', fetchMock)

    await expect(uploadScene(photo)).resolves.toEqual(scene)

    expect(fetchMock).toHaveBeenCalledOnce()

    const [url, options] = fetchMock.mock.calls[0]

    expect(url).toBe('http://127.0.0.1:8000/api/scenes')
    expect(options.method).toBe('POST')
    expect(options.headers).toBeUndefined()

    const body = options.body as FormData

    expect(body.get('photo')).toBe(photo)
  })

  it('uses the server validation error message', async () => {
    const photo = new File(['synthetic data'], 'room.jpg', {
      type: 'image/jpeg',
    })

    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 400,
        json: vi.fn().mockResolvedValue({
          detail: 'Photo could not be decoded.',
        }),
      }),
    )

    await expect(uploadScene(photo)).rejects.toThrow(
      'Photo could not be decoded.',
    )
  })

  it('deletes a scene and treats a missing scene as already cleaned up', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({ ok: true, status: 204 })
      .mockResolvedValueOnce({ ok: false, status: 404 })
    vi.stubGlobal('fetch', fetchMock)

    await expect(deleteScene('scene/123')).resolves.toBeUndefined()
    await expect(deleteScene('scene-404')).resolves.toBeUndefined()
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      'http://127.0.0.1:8000/api/scenes/scene%2F123',
      { method: 'DELETE' },
    )
  })

  it('reports non-404 cleanup failures', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false,
      status: 500,
      json: vi.fn().mockResolvedValue({ detail: 'Cleanup unavailable.' }),
    }))

    await expect(deleteScene('scene-123')).rejects.toThrow('Cleanup unavailable.')
  })

  it('coalesces concurrent deletes for the same scene', async () => {
    let finishDelete!: () => void
    const fetchMock = vi.fn().mockReturnValue(new Promise((resolve) => {
      finishDelete = () => resolve({ ok: true, status: 204 })
    }))
    vi.stubGlobal('fetch', fetchMock)

    const first = deleteScene('scene-shared')
    const second = deleteScene('scene-shared')
    expect(fetchMock).toHaveBeenCalledOnce()
    finishDelete()
    await expect(Promise.all([first, second])).resolves.toEqual([undefined, undefined])
  })

  it('uses a fallback when the error response is not JSON', async () => {
    const photo = new File(['synthetic data'], 'room.jpg', {
      type: 'image/jpeg',
    })

    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 413,
        json: vi.fn().mockRejectedValue(new Error('Invalid JSON')),
      }),
    )

    await expect(uploadScene(photo)).rejects.toThrow(
      'Upload failed (413)',
    )
  })

  it('propagates network errors', async () => {
    const photo = new File(['synthetic data'], 'room.jpg', {
      type: 'image/jpeg',
    })

    vi.stubGlobal(
      'fetch',
      vi.fn().mockRejectedValue(new Error('Network unavailable')),
    )

    await expect(uploadScene(photo)).rejects.toThrow(
      'Network unavailable',
    )
  })

  it('loads the reconstructed scene descriptor from the backend', async () => {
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
        position: [0, 0, 0],
        forward: [0, 0, -1],
        up: [0, 1, 0],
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
        vertices: 14400,
        triangles: 28000,
        layers: 6,
        bounds: {
          min: [-1, -1, -6],
          max: [1, 1, -1],
        },
      },
      layers: [
        {
          index: 0,
          triangle_start: 0,
          triangle_count: 100,
          depth_min: 0,
          depth_max: 1 / 6,
          mean_depth_m: 1.5,
        },
      ],
      elapsed_ms: 120,
    }

    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: vi.fn().mockResolvedValue(descriptor),
    })

    vi.stubGlobal('fetch', fetchMock)

    await expect(getSceneDescriptor('scene-123')).resolves.toEqual(
      descriptor,
    )

    expect(fetchMock).toHaveBeenCalledOnce()
    expect(fetchMock).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/api/scenes/scene-123/scene',
    )
  })

  it('reports when the reconstructed scene is not ready', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 404,
        json: vi.fn().mockResolvedValue({
          detail: 'Scene is not built for this scene id.',
        }),
      }),
    )

    await expect(getSceneDescriptor('scene-123')).rejects.toThrow(
      'Scene is not built for this scene id.',
    )
  })

  it('builds backend URLs for the scene glTF and its assets', () => {
    expect(getSceneAssetUrl('scene-123', 'scene.gltf')).toBe(
      'http://127.0.0.1:8000/api/scenes/scene-123/scene/scene.gltf',
    )

    expect(getSceneAssetUrl('scene-123', 'mesh.bin')).toBe(
      'http://127.0.0.1:8000/api/scenes/scene-123/scene/mesh.bin',
    )

    expect(getSceneAssetUrl('scene-123', 'texture.png')).toBe(
      'http://127.0.0.1:8000/api/scenes/scene-123/scene/texture.png',
    )
  })
})
