
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { getBackendConfig, sendOffer } from '../services/signaling'
import { useWebRTC } from './useWebRTC'

vi.mock('../services/signaling', () => ({
  getBackendConfig: vi.fn(),
  sendOffer: vi.fn(),
}))

class MockMediaStream {
  tracks: MediaStreamTrack[] = []

  getTracks() {
    return this.tracks
  }

  addTrack(track: MediaStreamTrack) {
    this.tracks.push(track)
  }

  removeTrack(track: MediaStreamTrack) {
    this.tracks = this.tracks.filter((item) => item !== track)
  }
}

class MockDataChannel {
  label: string
  readyState = 'connecting'
  onopen: (() => void) | null = null
  onmessage: ((event: MessageEvent) => void) | null = null
  onclose: (() => void) | null = null
  send = vi.fn()
  close = vi.fn(() => {
    this.readyState = 'closed'
  })

  constructor(label: string) {
    this.label = label
  }
}

class MockPeerConnection {
  static instances: MockPeerConnection[] = []

  connectionState = 'new'
  iceGatheringState = 'complete'
  localDescription: RTCSessionDescriptionInit | null = null

  ontrack: ((event: RTCTrackEvent) => void) | null = null
  onconnectionstatechange: (() => void) | null = null

  addTransceiver = vi.fn()
  createDataChannel = vi.fn((label: string) => new MockDataChannel(label))
  createOffer = vi.fn(async () => ({
    type: 'offer' as RTCSdpType,
    sdp: 'mock-offer-sdp',
  }))
  setLocalDescription = vi.fn(async (description: RTCSessionDescriptionInit) => {
    this.localDescription = description
  })
  setRemoteDescription = vi.fn(async () => undefined)
  addEventListener = vi.fn()
  removeEventListener = vi.fn()

  close = vi.fn(() => {
    this.connectionState = 'closed'
  })

  constructor() {
    MockPeerConnection.instances.push(this)
  }
}

describe('useWebRTC', () => {
  beforeEach(() => {
    MockPeerConnection.instances = []

    vi.stubGlobal('RTCPeerConnection', MockPeerConnection)
    vi.stubGlobal('MediaStream', MockMediaStream)

    vi.mocked(getBackendConfig).mockResolvedValue({
      signaling_url: 'http://127.0.0.1:8000',
      video_fps: 10,
      frame_size: [640, 480],
    })

    vi.mocked(sendOffer).mockResolvedValue({
      sdp: 'mock-answer-sdp',
      type: 'answer',
    })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.clearAllMocks()
  })

  it('starts in the disconnected state', () => {
    const { result } = renderHook(() => useWebRTC())

    expect(result.current.connectionStatus).toBe('disconnected')
    expect(result.current.stream).toBeNull()
    expect(result.current.dataChannel).toBeNull()
    expect(result.current.error).toBeNull()
  })

  it('creates a peer connection with the expected configuration', async () => {
    const { result } = renderHook(() => useWebRTC())

    await act(async () => {
      await result.current.connect()
    })

    expect(MockPeerConnection.instances).toHaveLength(1)

    expect(MockPeerConnection.instances[0]).toBeDefined()
    expect(MockPeerConnection.instances[0].addTransceiver).toHaveBeenCalledWith(
      'video',
      { direction: 'recvonly' },
    )
  })

  it('creates the actions data channel', async () => {
    const { result } = renderHook(() => useWebRTC())

    await act(async () => {
      await result.current.connect()
    })

    const peer = MockPeerConnection.instances[0]

    expect(peer).toBeDefined()
    expect(peer.createDataChannel).toHaveBeenCalledWith('actions')
    expect(result.current.dataChannel?.label).toBe('actions')
  })

  it('sends the SDP offer and applies the remote answer', async () => {
    const { result } = renderHook(() => useWebRTC())

    await act(async () => {
      await result.current.connect()
    })

    const peer = MockPeerConnection.instances[0]

    expect(sendOffer).toHaveBeenCalledWith(
      'http://127.0.0.1:8000',
      {
        sdp: 'mock-offer-sdp',
        type: 'offer',
      },
    )

    expect(peer.setRemoteDescription).toHaveBeenCalledWith({
      sdp: 'mock-answer-sdp',
      type: 'answer',
    })
  })

  it('disconnects and closes the peer and data channel', async () => {
    const { result } = renderHook(() => useWebRTC())

    await act(async () => {
      await result.current.connect()
    })

    const peer = MockPeerConnection.instances[0]
    const channel = result.current.dataChannel

    expect(peer).toBeDefined()
    expect(channel).not.toBeNull()

    act(() => {
      result.current.disconnect()
    })

    expect(channel?.close).toHaveBeenCalled()
    expect(peer.close).toHaveBeenCalled()
    expect(result.current.connectionStatus).toBe('disconnected')
    expect(result.current.dataChannel).toBeNull()
    expect(result.current.stream).toBeNull()
  })

  it('reports backend connection errors', async () => {
    vi.mocked(getBackendConfig).mockRejectedValueOnce(
      new Error('Backend unavailable'),
    )

    const { result } = renderHook(() => useWebRTC())

    await act(async () => {
      await result.current.connect()
    })

    expect(result.current.connectionStatus).toBe('failed')
    expect(result.current.error).toBe('Backend unavailable')
  })

  it('closes the peer connection when the hook unmounts', async () => {
    const { result, unmount } = renderHook(() => useWebRTC())

    await act(async () => {
      await result.current.connect()
    })

    const peer = MockPeerConnection.instances[0]
    const channel = result.current.dataChannel

    unmount()

    expect(channel?.close).toHaveBeenCalled()
    expect(peer.close).toHaveBeenCalled()
  })
})
