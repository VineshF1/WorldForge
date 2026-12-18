export const BACKEND_URL =
  import.meta.env.VITE_SIGNALING_URL ?? 'http://127.0.0.1:8000'

export interface BackendConfig {
  signaling_url: string
  video_fps: number
  frame_size: [number, number]
}

export interface SignalingAnswer {
  sdp: string
  type: 'answer'
}

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options)

  if (!response.ok) {
    const detail = await response.text()
    throw new Error(`Backend error (${response.status}): ${detail}`)
  }

  return response.json() as Promise<T>
}

export async function getBackendConfig(): Promise<BackendConfig> {
  return fetchJson<BackendConfig>(`${BACKEND_URL}/api/config`)
}

export async function sendOffer(
  signalingUrl: string,
  offer: RTCSessionDescriptionInit,
): Promise<SignalingAnswer> {
  return fetchJson<SignalingAnswer>(
    `${signalingUrl.replace(/\/$/, '')}/offer`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(offer),
    },
  )
}
