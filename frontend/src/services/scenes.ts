
import { BACKEND_URL } from './signaling'

export interface SceneResponse {
  scene_id: string
  width: number
  height: number
  warnings: string[]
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
