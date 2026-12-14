import { useCallback, useEffect, useRef, useState } from 'react'
import { getBackendConfig, sendOffer } from '../services/signaling'

export type ConnectionStatus =
  | 'connecting'
  | 'connected'
  | 'disconnected'
  | 'failed'

function waitForIceGathering(peer: RTCPeerConnection): Promise<void> {
  if (peer.iceGatheringState === 'complete') {
    return Promise.resolve()
  }

  return new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      cleanup()
      reject(new Error('ICE candidate gathering timed out'))
    }, 15000)

    const handleStateChange = () => {
      if (peer.iceGatheringState === 'complete') {
        cleanup()
        resolve()
      }
    }

    const cleanup = () => {
      window.clearTimeout(timeout)
      peer.removeEventListener(
        'icegatheringstatechange',
        handleStateChange,
      )
    }

    peer.addEventListener(
      'icegatheringstatechange',
      handleStateChange,
    )

    handleStateChange()
  })
}

export function useWebRTC() {
  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>('connecting')
  const [stream, setStream] = useState<MediaStream | null>(null)
  const [latency, setLatency] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  const pcRef = useRef<RTCPeerConnection | null>(null)
  const channelRef = useRef<RTCDataChannel | null>(null)
  const pingIntervalRef = useRef<number | null>(null)
  const pendingPings = useRef<Map<number, number>>(new Map())

  const disconnect = useCallback(() => {
    if (pingIntervalRef.current !== null) {
      window.clearInterval(pingIntervalRef.current)
      pingIntervalRef.current = null
    }

    pendingPings.current.clear()

    if (channelRef.current) {
      channelRef.current.close()
      channelRef.current = null
    }

    if (pcRef.current) {
      pcRef.current.close()
      pcRef.current = null
    }

    setStream(null)
    setLatency(null)
    setConnectionStatus('disconnected')
  }, [])

  useEffect(() => {
    let cancelled = false
    let peer: RTCPeerConnection | null = null
    let channel: RTCDataChannel | null = null

    const connect = async () => {
      try {
        setConnectionStatus('connecting')
        setError(null)

        const config = await getBackendConfig()
        if (cancelled) return

        peer = new RTCPeerConnection()
        pcRef.current = peer

        peer.addTransceiver('video', { direction: 'recvonly' })

        channel = peer.createDataChannel('actions')
        channelRef.current = channel

        peer.ontrack = (event) => {
          if (cancelled) return

          const receivedStream =
            event.streams[0] ?? new MediaStream([event.track])

          setStream(receivedStream)
        }

        peer.onconnectionstatechange = () => {
          if (cancelled || !peer) return

          if (peer.connectionState === 'connected') {
            setConnectionStatus('connected')
          } else if (peer.connectionState === 'failed') {
            setConnectionStatus('failed')
            setError('WebRTC connection failed')
          } else if (
            peer.connectionState === 'disconnected' ||
            peer.connectionState === 'closed'
          ) {
            setConnectionStatus('disconnected')
          }
        }

        channel.onopen = () => {
          if (cancelled) return

          const sendPing = () => {
            if (channel?.readyState !== 'open') return

            const timestamp = performance.now()
            pendingPings.current.set(timestamp, timestamp)

            // Keep the pending ping collection bounded.
            if (pendingPings.current.size > 10) {
              const oldest = pendingPings.current.keys().next().value
              if (oldest !== undefined) {
                pendingPings.current.delete(oldest)
              }
            }

            channel.send(JSON.stringify({
              type: 'ping',
              t: timestamp,
            }))
          }

          sendPing()
          pingIntervalRef.current = window.setInterval(sendPing, 2000)
        }

        channel.onmessage = (event) => {
          if (cancelled) return

          try {
            const message: unknown = JSON.parse(event.data)

            if (
              typeof message === 'object' &&
              message !== null &&
              'type' in message &&
              't' in message &&
              message.type === 'pong' &&
              typeof message.t === 'number'
            ) {
              const sentAt = pendingPings.current.get(message.t)

              if (sentAt !== undefined) {
                setLatency(
                  Math.round(performance.now() - sentAt),
                )
                pendingPings.current.delete(message.t)
              }
            }
          } catch {
            // Ignore invalid JSON messages.
          }
        }

        const offer = await peer.createOffer()
        await peer.setLocalDescription(offer)

        // Wait until all ICE candidates are included in the SDP.
        await waitForIceGathering(peer)

        if (cancelled || !peer.localDescription) return

        const answer = await sendOffer(config.signaling_url, {
          sdp: peer.localDescription.sdp ?? '',
          type: 'offer',
        })

        if (cancelled) return

        await peer.setRemoteDescription(answer)
      } catch (cause) {
        if (cancelled) return

        setConnectionStatus('failed')
        setError(
          cause instanceof Error
            ? cause.message
            : 'Unable to connect to backend',
        )

        if (channel && channel.readyState !== 'closed') {
          channel.close()
        }

        if (peer && peer.connectionState !== 'closed') {
          peer.close()
        }

        if (pcRef.current === peer) {
          pcRef.current = null
        }

        if (channelRef.current === channel) {
          channelRef.current = null
        }
      }
    }

    void connect()

    return () => {
      cancelled = true

      if (pingIntervalRef.current !== null) {
        window.clearInterval(pingIntervalRef.current)
        pingIntervalRef.current = null
      }

      pendingPings.current.clear()

      if (channel && channel.readyState !== 'closed') {
        channel.close()
      }

      if (peer && peer.connectionState !== 'closed') {
        peer.close()
      }

      if (pcRef.current === peer) {
        pcRef.current = null
      }

      if (channelRef.current === channel) {
        channelRef.current = null
      }
    }
  }, [])

  return {
    connectionStatus,
    stream,
    latency,
    error,
    disconnect,
  }
}
