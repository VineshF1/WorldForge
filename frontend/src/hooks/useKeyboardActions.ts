
import { useEffect, useState } from 'react'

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
  q: 'PICK_OBJECT',
  escape: 'STOP',
  r: 'RESET',
}

export function useKeyboardActions() {
  const [lastAction, setLastAction] = useState<Action>('NOOP')
  const [seq, setSeq] = useState(0)

  const reset = () => {
    setLastAction('NOOP')
    setSeq(0)
  }

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      const target = event.target

      if (
        target instanceof HTMLElement &&
        (target instanceof HTMLInputElement ||
          target instanceof HTMLTextAreaElement ||
          target.isContentEditable ||
          target.closest('[contenteditable="true"]'))
      ) {
        return
      }

      const action = KEY_ACTIONS[event.key.toLowerCase()]

      if (!action) return

      event.preventDefault()

      if (event.repeat) return

      setLastAction(action)
      setSeq((previousSeq) => previousSeq + 1)
    }

    window.addEventListener('keydown', handleKeyDown)

    return () => {
      window.removeEventListener('keydown', handleKeyDown)
    }
  }, [])

  return { lastAction, seq, reset }
}
