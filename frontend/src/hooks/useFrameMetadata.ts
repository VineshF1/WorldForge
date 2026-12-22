import { useEffect, useState } from 'react'
import { parseFrameMetadata } from '../services/frames'
import type { FrameMetadata } from '../services/frames'

interface ChannelFrameMetadata {
  channel: RTCDataChannel
  metadata: FrameMetadata
}

export function useFrameMetadata(
  channel: RTCDataChannel | null,
): FrameMetadata | null {
  const [current, setCurrent] = useState<ChannelFrameMetadata | null>(null)

  useEffect(() => {
    if (!channel) return

    const handleMessage = (event: MessageEvent) => {
      const metadata = parseFrameMetadata(event.data)

      if (metadata) {
        setCurrent({ channel, metadata })
      }
    }

    channel.addEventListener('message', handleMessage)

    return () => {
      channel.removeEventListener('message', handleMessage)
    }
  }, [channel])

  // A metadata message belongs to the channel that delivered it; a new
  // connection or a disconnect must not reuse the previous scene's label.
  return current && current.channel === channel ? current.metadata : null
}
