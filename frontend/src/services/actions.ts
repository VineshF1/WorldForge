
export type ActionName =
  | 'MOVE_FORWARD'
  | 'MOVE_BACKWARD'
  | 'TURN_LEFT'
  | 'TURN_RIGHT'
  | 'PICK_OBJECT'
  | 'STOP'
  | 'RESET'

export interface ActionAck {
  type: 'ack'
  seq: number
  server_t: number
  accepted: boolean
  error?: string
}

const sentTimes = new Map<number, number>()
const MAX_SENT_TIMES = 200

export function sendAction(
  channel: RTCDataChannel | null,
  action: ActionName,
  seq: number,
): boolean {
  if (!channel || channel.readyState !== 'open') {
    return false
  }

  const t = performance.now()

  try {
    channel.send(
      JSON.stringify({
        type: 'action',
        action,
        seq,
        t,
      }),
    )

    sentTimes.set(seq, t)

    while (sentTimes.size > MAX_SENT_TIMES) {
      const oldestSeq = sentTimes.keys().next().value
      if (oldestSeq === undefined) break
      sentTimes.delete(oldestSeq)
    }

    return true
  } catch {
    return false
  }
}

export function getSentActionTime(seq: number): number | undefined {
  return sentTimes.get(seq)
}

export function removeSentActionTime(seq: number): void {
  sentTimes.delete(seq)
}

export function parseAck(data: unknown): ActionAck | null {
  let value: unknown = data

  if (typeof data === 'string') {
    try {
      value = JSON.parse(data)
    } catch {
      return null
    }
  }

  if (!value || typeof value !== 'object') {
    return null
  }

  const ack = value as Record<string, unknown>

  if (
    ack.type !== 'ack' ||
    !Number.isInteger(ack.seq) ||
    typeof ack.server_t !== 'number' ||
    !Number.isFinite(ack.server_t) ||
    typeof ack.accepted !== 'boolean' ||
    (ack.error !== undefined && typeof ack.error !== 'string')
  ) {
    return null
  }

  return {
    type: 'ack',
    seq: ack.seq as number,
    server_t: ack.server_t,
    accepted: ack.accepted,
    ...(typeof ack.error === 'string' ? { error: ack.error } : {}),
  }
}
