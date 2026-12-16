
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
      peer.removeEventListener('icegatheringstatechange', handleStateChange)
    }

    peer.addEventListener('icegatheringstatechange', handleStateChange)
    handleStateChange()
  })
}

export function useWebRTC() {
  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>('disconnected')
  const [stream, setStream] = useState<MediaStream | null>(null)
  const [dataChannel, setDataChannel] = useState<RTCDataChannel | null>(null)
  const [latency, setLatency] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  const mediaStreamRef = useRef<MediaStream>(new MediaStream())
  const pcRef = useRef<RTCPeerConnection | null>(null)
  const channelRef = useRef<RTCDataChannel | null>(null)
  const pingIntervalRef = useRef<number | null>(null)
  const pendingPings = useRef<Map<number, number>>(new Map())
  const connectingRef = useRef(false)

  const clearPingInterval = useCallback(() => {
    if (pingIntervalRef.current !== null) {
      window.clearInterval(pingIntervalRef.current)
      pingIntervalRef.current = null
    }

    pendingPings.current.clear()
  }, [])

  const configureDataChannel = useCallback(
    (channel: RTCDataChannel) => {
      channelRef.current = channel
      setDataChannel(channel)

      channel.onopen = () => {
        if (!connectingRef.current) return

        const sendPing = () => {
          if (
            !connectingRef.current ||
            channel.readyState !== 'open'
          ) {
            return
          }

          const timestamp = performance.now()
          pendingPings.current.set(timestamp, timestamp)

          if (pendingPings.current.size > 10) {
            const oldest = pendingPings.current.keys().next().value

            if (oldest !== undefined) {
              pendingPings.current.delete(oldest)
            }
          }

          channel.send(
            JSON.stringify({
              type: 'ping',
              t: timestamp,
            }),
          )
        }

        sendPing()
        pingIntervalRef.current = window.setInterval(sendPing, 2000)
      }

      channel.onmessage = (event) => {
        if (!connectingRef.current) return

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
              setLatency(Math.round(performance.now() - sentAt))
              pendingPings.current.delete(message.t)
            }
          }
        } catch {
          // Ignore invalid JSON messages.
        }
      }
    },
    [],
  )

  const disconnect = useCallback(() => {
    connectingRef.current = false

    clearPingInterval()

    if (channelRef.current) {
      channelRef.current.close()
      channelRef.current = null
    }

    if (pcRef.current) {
      pcRef.current.close()
      pcRef.current = null
    }

    mediaStreamRef.current.getTracks().forEach((track) => {
      mediaStreamRef.current.removeTrack(track)
    })

    setDataChannel(null)
    setStream(null)
    setLatency(null)
    setConnectionStatus('disconnected')
  }, [clearPingInterval])

  const connect = useCallback(async () => {
    if (connectingRef.current || pcRef.current) return

    connectingRef.current = true
    setConnectionStatus('connecting')
    setError(null)

    let peer: RTCPeerConnection | null = null
    let channel: RTCDataChannel | null = null

    try {
      const config = await getBackendConfig()

      if (!connectingRef.current) return

      peer = new RTCPeerConnection({ iceServers: [] })
      pcRef.current = peer

      peer.addTransceiver('video', {
        direction: 'recvonly',
      })

      channel = peer.createDataChannel('actions')
      configureDataChannel(channel)

      peer.ontrack = (event) => {
        if (!connectingRef.current) return

        if (!mediaStreamRef.current.getTracks().includes(event.track)) {
          mediaStreamRef.current.addTrack(event.track)
        }

        setStream(mediaStreamRef.current)
      }

      peer.onconnectionstatechange = () => {
        if (!connectingRef.current) return

        if (peer?.connectionState === 'connected') {
          setConnectionStatus('connected')
        } else if (peer?.connectionState === 'failed') {
          setConnectionStatus('failed')
          setError('WebRTC connection failed')
        } else if (
          peer?.connectionState === 'disconnected' ||
          peer?.connectionState === 'closed'
        ) {
          setConnectionStatus('disconnected')
        }
      }

      const offer = await peer.createOffer()
      await peer.setLocalDescription(offer)

      await waitForIceGathering(peer)

      if (!connectingRef.current || !peer.localDescription) return

      const answer = await sendOffer(config.signaling_url, {
        sdp: peer.localDescription.sdp ?? '',
        type: 'offer',
      })

      if (!connectingRef.current) return

      await peer.setRemoteDescription(answer)
    } catch (cause) {
      if (!connectingRef.current) return

      setConnectionStatus('failed')
      setError(
        cause instanceof Error
          ? cause.message
          : 'Unable to connect to backend',
      )

      clearPingInterval()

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

      mediaStreamRef.current.getTracks().forEach((track) => {
        mediaStreamRef.current.removeTrack(track)
      })

      setDataChannel(null)
      setStream(null)
      setLatency(null)
      connectingRef.current = false
    }
  }, [clearPingInterval, configureDataChannel])

  useEffect(() => {
    return () => {
      connectingRef.current = false

      clearPingInterval()

      if (channelRef.current) {
        channelRef.current.close()
      }

      if (pcRef.current) {
        pcRef.current.close()
      }

      mediaStreamRef.current.getTracks().forEach((track) => {
        mediaStreamRef.current.removeTrack(track)
      })
    }
  }, [clearPingInterval])

  return {
    connectionStatus,
    stream,
    dataChannel,
    latency,
    error,
    connect,
    disconnect,
  }
}
