
import { useEffect, useState } from 'react'

const KEY_ACTIONS = {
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

export function useKeyboardControls() {
  const [pressedKeys, setPressedKeys] = useState([])

  const activeKey = pressedKeys[pressedKeys.length - 1]
  const currentAction = activeKey
    ? KEY_ACTIONS[activeKey]
    : 'NOOP'

  useEffect(() => {
    const handleKeyDown = (event) => {
      const key = event.key.toLowerCase()

      if (!KEY_ACTIONS[key]) return

      event.preventDefault()

      if (event.repeat) return

      setPressedKeys((previous) =>
        previous.includes(key) ? previous : [...previous, key],
      )
    }

    const handleKeyUp = (event) => {
      const key = event.key.toLowerCase()

      if (!KEY_ACTIONS[key]) return

      setPressedKeys((previous) =>
        previous.filter((pressedKey) => pressedKey !== key),
      )
    }

    const handleBlur = () => {
      setPressedKeys([])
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

  return { currentAction, pressedKeys }
}
