
import { useCallback, useEffect, useRef, useState } from 'react'
import {
  getSentActionTime,
  parseAck,
  removeSentActionTime,
  sendAction,
  type ActionAck,
  type ActionName,
} from '../services/actions'

interface LastAck {
  seq: number
  accepted: boolean
  error?: string
  latency: number
}

interface UseActionChannelResult {
  lastAck: LastAck | null
  avgLatency: number | null
  sendManualAction: (action: ActionName, seq: number) => boolean
}

export function useActionChannel(
  channel: RTCDataChannel | null,
  seq: number,
  lastAction: ActionName | 'NONE',
): UseActionChannelResult {
  const [lastAck, setLastAck] = useState<LastAck | null>(null)
  const [avgLatency, setAvgLatency] = useState<number | null>(null)

  const latencySamples = useRef<number[]>([])
  const lastSentSeq = useRef(0)
  const pendingAction = useRef<{ seq: number; action: ActionName } | null>(
    null,
  )
  useEffect(() => {
    lastSentSeq.current = 0
  }, [channel])

  const sendCurrentAction = useCallback(
    (actionSeq: number, action: ActionName) => {
      if (!channel || actionSeq === lastSentSeq.current) return

      if (sendAction(channel, action, actionSeq)) {
        lastSentSeq.current = actionSeq
        pendingAction.current = null
      }
    },
    [channel],
  )

  useEffect(() => {
    if (seq < 1 || lastAction === 'NONE') return

    const action = lastAction as ActionName
    pendingAction.current = { seq, action }

    if (channel?.readyState === 'open') {
      sendCurrentAction(seq, action)
    }
  }, [seq, lastAction, channel, sendCurrentAction])

  useEffect(() => {
    if (!channel) return

    const handleOpen = () => {
      const pending = pendingAction.current

      if (pending) {
        sendCurrentAction(pending.seq, pending.action)
      }
    }

    const handleMessage = (event: MessageEvent) => {
      const ack: ActionAck | null = parseAck(event.data)
      if (!ack) return

      const sentAt = getSentActionTime(ack.seq)
      if (sentAt === undefined) return

      const latency = Math.max(0, performance.now() - sentAt)

      removeSentActionTime(ack.seq)

      setLastAck({
        seq: ack.seq,
        accepted: ack.accepted,
        ...(ack.error ? { error: ack.error } : {}),
        latency,
      })

      latencySamples.current = [
        ...latencySamples.current,
        latency,
      ].slice(-20)

      const average =
        latencySamples.current.reduce((sum, sample) => sum + sample, 0) /
        latencySamples.current.length

      setAvgLatency(average)
    }

    channel.addEventListener('open', handleOpen)
    channel.addEventListener('message', handleMessage)

    if (channel.readyState === 'open') {
      handleOpen()
    }

    return () => {
      channel.removeEventListener('open', handleOpen)
      channel.removeEventListener('message', handleMessage)
    }
  }, [channel, sendCurrentAction])

  const sendManualAction = useCallback(
    (action: ActionName, actionSeq: number) => {
      const sent = sendAction(channel, action, actionSeq)

      if (sent) {
        lastSentSeq.current = Math.max(lastSentSeq.current, actionSeq)
        pendingAction.current = null
      }

      return sent
    },
    [channel],
  )

  return {
    lastAck,
    avgLatency,
    sendManualAction,
  }
}
