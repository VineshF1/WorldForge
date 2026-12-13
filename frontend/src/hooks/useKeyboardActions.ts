import { useEffect, useRef, useState } from 'react'

export type Action =
  | 'NOOP'
  | 'MOVE_FORWARD'
  | 'MOVE_BACKWARD'
  | 'TURN_LEFT'
  | 'TURN_RIGHT'
  | 'PICK_OBJECT'
  | 'STOP'
  | 'RESET'

const KEY_ACTIONS: Record<string, Action> = {
  w: 'MOVE_FORWARD',
  arrowup: 'MOVE_FORWARD',
  s: 'MOVE_BACKWARD',
  arrowdown: 'MOVE_BACKWARD',
  a: 'TURN_LEFT',
  arrowleft: 'TURN_LEFT',
  d: 'TURN_RIGHT',
  arrowright: 'TURN_RIGHT',
  e: 'PICK_OBJECT',
  escape: 'STOP',
  r: 'RESET',
}

// NOOP stays the wire value (contract index 0); the UI just has no word for it.
export function actionLabel(action: Action): string {
  return action === 'NOOP' ? 'NONE' : action.replaceAll('_', ' ')
}

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false

  return (
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    target.isContentEditable ||
    target.closest('[contenteditable="true"]') !== null
  )
}

export function useKeyboardActions() {
  const [lastAction, setLastAction] = useState<Action>('NOOP')
  const [seq, setSeq] = useState(0)
  const heldKeys = useRef<string[]>([])

  const reset = () => {
    heldKeys.current = []
    setLastAction('NOOP')
    setSeq(0)
  }

  useEffect(() => {
    const release = (key: string) => {
      const index = heldKeys.current.indexOf(key)

      if (index !== -1) heldKeys.current.splice(index, 1)
    }

    // Several mapped keys can be down at once; show the most recent one still held.
    const showHeld = () => {
      const latestKey = heldKeys.current.at(-1)
      setLastAction(latestKey ? KEY_ACTIONS[latestKey] : 'NOOP')
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (isTypingTarget(event.target)) return

      const key = event.key.toLowerCase()
      const action = KEY_ACTIONS[key]

      if (!action) return

      event.preventDefault()

      if (event.repeat) return

      release(key)
      heldKeys.current.push(key)
      setLastAction(action)
      setSeq((previousSeq) => previousSeq + 1)
    }

    const handleKeyUp = (event: KeyboardEvent) => {
      const key = event.key.toLowerCase()

      if (!KEY_ACTIONS[key]) return

      release(key)
      showHeld()
    }

    const handleBlur = () => {
      heldKeys.current = []
      setLastAction('NOOP')
    }

    window.addEventListener('keydown', handleKeyDown)
    window.addEventListener('keyup', handleKeyUp)
    window.addEventListener('blur', handleBlur)

    return () => {
      window.removeEventListener('keydown', handleKeyDown)
      window.removeEventListener('keyup', handleKeyUp)
      window.removeEventListener('blur', handleBlur)
    }
  }, [])

  return { lastAction, seq, reset }
}
