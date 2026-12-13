
import { renderHook, act } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { useKeyboardActions } from './useKeyboardActions'

describe('useKeyboardActions', () => {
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
    const { result } = renderHook(() => useKeyboardActions())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key }))
    })

    expect(result.current.lastAction).toBe(expectedAction)
    expect(result.current.seq).toBe(1)
  })

  it('increments seq when a valid key is pressed', () => {
    const { result } = renderHook(() => useKeyboardActions())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'w' }))
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'd' }))
    })

    expect(result.current.lastAction).toBe('TURN_RIGHT')
    expect(result.current.seq).toBe(2)
  })

  it('does not increment seq for repeated key events', () => {
    const { result } = renderHook(() => useKeyboardActions())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'w' }))
      window.dispatchEvent(
        new KeyboardEvent('keydown', { key: 'w', repeat: true }),
      )
    })

    expect(result.current.lastAction).toBe('MOVE_FORWARD')
    expect(result.current.seq).toBe(1)
  })

  it('ignores keyboard input from an input element', () => {
    const { result } = renderHook(() => useKeyboardActions())
    const input = document.createElement('input')
    document.body.appendChild(input)

    act(() => {
      input.dispatchEvent(
        new KeyboardEvent('keydown', { key: 'w', bubbles: true }),
      )
    })

    expect(result.current.lastAction).toBe('NOOP')
    expect(result.current.seq).toBe(0)

    input.remove()
  })

  it('ignores unmapped keys', () => {
    const { result } = renderHook(() => useKeyboardActions())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'x' }))
    })

    expect(result.current.lastAction).toBe('NOOP')
    expect(result.current.seq).toBe(0)
  })

  it('resets the last action and sequence counter', () => {
    const { result } = renderHook(() => useKeyboardActions())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'w' }))
    })

    act(() => {
      result.current.reset()
    })

    expect(result.current.lastAction).toBe('NOOP')
    expect(result.current.seq).toBe(0)
  })

  it('shows none again when the key is released', () => {
    const { result } = renderHook(() => useKeyboardActions())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'w' }))
      window.dispatchEvent(new KeyboardEvent('keyup', { key: 'w' }))
    })

    expect(result.current.lastAction).toBe('NOOP')
    expect(result.current.seq).toBe(1)
  })

  it('falls back to a mapped key that is still held', () => {
    const { result } = renderHook(() => useKeyboardActions())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'w' }))
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'd' }))
    })

    expect(result.current.lastAction).toBe('TURN_RIGHT')

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keyup', { key: 'd' }))
    })

    expect(result.current.lastAction).toBe('MOVE_FORWARD')
  })

  it('clears the action when the window loses focus', () => {
    const { result } = renderHook(() => useKeyboardActions())

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'w' }))
    })

    act(() => {
      window.dispatchEvent(new Event('blur'))
    })

    expect(result.current.lastAction).toBe('NOOP')
  })

  it('removes the keyboard listener when unmounted', () => {
    const removeListener = vi.spyOn(window, 'removeEventListener')
    const { unmount } = renderHook(() => useKeyboardActions())

    unmount()

    expect(removeListener).toHaveBeenCalledWith(
      'keydown',
      expect.any(Function),
    )
    expect(removeListener).toHaveBeenCalledWith('keyup', expect.any(Function))
    expect(removeListener).toHaveBeenCalledWith('blur', expect.any(Function))

    removeListener.mockRestore()
  })
})
