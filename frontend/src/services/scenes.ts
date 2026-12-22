
import { BACKEND_URL } from './signaling'

export interface SceneResponse {
  scene_id: string
  width: number
  height: number
  warnings: string[]
}

export interface SceneDescriptor {
  scene_id: string
  representation: string
  ready: boolean
  source: {
    width: number
    height: number
    sha256: string
  }
  camera: {
    fov_degrees: number
    vertical_fov_degrees: number
    aspect: number
    focal_px: number
    grid: [number, number]
    position: [number, number, number]
    forward: [number, number, number]
    up: [number, number, number]
  }
  scale: {
    mode: string
    near_m: number
    far_m: number
    note: string
  }
  mesh: {
    gltf: string
    buffer: string
    texture: string
    vertices: number
    triangles: number
    layers: number
    bounds: {
      min: [number, number, number]
      max: [number, number, number]
    }
  }
  layers: Array<{
    index: number
    triangle_start: number
    triangle_count: number
    depth_min: number
    depth_max: number
    mean_depth_m: number | null
  }>
  elapsed_ms: number
}

export type SceneAsset = 'scene.gltf' | 'mesh.bin' | 'texture.png'

const sceneDeletes = new Map<string, Promise<void>>()

function getSceneBaseUrl(sceneId: string) {
  return `${BACKEND_URL}/api/scenes/${encodeURIComponent(sceneId)}/scene`
}

export function getSceneAssetUrl(sceneId: string, asset: SceneAsset) {
  return `${getSceneBaseUrl(sceneId)}/${asset}`
}

export async function getSceneDescriptor(
  sceneId: string,
): Promise<SceneDescriptor> {
  const response = await fetch(getSceneBaseUrl(sceneId))

  if (!response.ok) {
    let detail = `Scene loading failed (${response.status})`

    try {
      const body: { detail?: string } = await response.json()
      if (body.detail) {
        detail = body.detail
      }
    } catch {
      // Keep the fallback error when the response is not JSON.
    }

    throw new Error(detail)
  }

  return (await response.json()) as SceneDescriptor
}

export async function uploadScene(photo: File): Promise<SceneResponse> {
  const formData = new FormData()
  formData.append('photo', photo)

  const response = await fetch(`${BACKEND_URL}/api/scenes`, {
    method: 'POST',
    body: formData,
  })

  if (!response.ok) {
    let detail = `Upload failed (${response.status})`

    try {
      const body: { detail?: string } = await response.json()
      if (body.detail) {
        detail = body.detail
      }
    } catch {
      // Keep the fallback error when the response is not JSON.
    }

    throw new Error(detail)
  }

  return (await response.json()) as SceneResponse
}

export async function deleteScene(sceneId: string): Promise<void> {
  const existing = sceneDeletes.get(sceneId)
  if (existing) return existing

  const deletion = performSceneDelete(sceneId).finally(() => {
    sceneDeletes.delete(sceneId)
  })
  sceneDeletes.set(sceneId, deletion)
  return deletion
}

async function performSceneDelete(sceneId: string): Promise<void> {
  const response = await fetch(`${BACKEND_URL}/api/scenes/${encodeURIComponent(sceneId)}`, {
    method: 'DELETE',
  })

  if (response.ok || response.status === 404) return

  let detail = `Scene cleanup failed (${response.status})`
  try {
    const body: { detail?: string } = await response.json()
    if (body.detail) detail = body.detail
  } catch {
    // Preserve the status fallback for non-JSON responses.
  }
  throw new Error(detail)
}
