
import { renderHook, act } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { useKeyboardControls } from './useKeyboardControls'

describe('useKeyboardControls', () => {
  it.each([
    ['w', 'MOVE_FORWARD'],
    ['ArrowUp', 'MOVE_FORWARD'],
    ['s', 'MOVE_BACKWARD'],
    ['ArrowDown', 'MOVE_BACKWARD'],
    ['a', 'TURN_LEFT'],
    ['ArrowLeft', 'TURN_LEFT'],
    ['d', 'TURN_RIGHT'],
    ['ArrowRight', 'TURN_RIGHT'],
    ['e', 'PICK_OBJECT'],
    ['Escape', 'STOP'],
    ['r', 'RESET'],
  ])('maps %s to %s', (key, expectedAction) => {
    const { result } = renderHook(() => useKeyboardControls())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key }))
    })

    expect(result.current.currentAction).toBe(expectedAction)
  })

  it('returns to NOOP when all keys are released', () => {
    const { result } = renderHook(() => useKeyboardControls())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'w' }))
      window.dispatchEvent(new KeyboardEvent('keyup', { key: 'w' }))
    })

    expect(result.current.currentAction).toBe('NOOP')
    expect(result.current.pressedKeys).toEqual([])
  })

  it('preserves the remaining key when another key is released', () => {
    const { result } = renderHook(() => useKeyboardControls())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'w' }))
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'd' }))
      window.dispatchEvent(new KeyboardEvent('keyup', { key: 'w' }))
    })

    expect(result.current.currentAction).toBe('TURN_RIGHT')
    expect(result.current.pressedKeys).toEqual(['d'])
  })

  it('clears pressed keys when the browser loses focus', () => {
    const { result } = renderHook(() => useKeyboardControls())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'w' }))
      window.dispatchEvent(new Event('blur'))
    })

    expect(result.current.currentAction).toBe('NOOP')
    expect(result.current.pressedKeys).toEqual([])
  })

  it('ignores unmapped keys', () => {
    const { result } = renderHook(() => useKeyboardControls())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'x' }))
    })

    expect(result.current.currentAction).toBe('NOOP')
    expect(result.current.pressedKeys).toEqual([])
  })
})
