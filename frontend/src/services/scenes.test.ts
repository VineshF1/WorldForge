import { afterEach, describe, expect, it, vi } from 'vitest'
import { uploadScene } from './scenes'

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
})