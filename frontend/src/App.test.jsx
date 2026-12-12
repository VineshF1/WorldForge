
import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import App from './App'

describe('WorldForge Dashboard', () => {
  it('renders the WorldForge heading', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', { name: 'WorldForge' }),
    ).toBeInTheDocument()
  })

  it('renders the simulation viewport', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', { name: 'Environment Preview' }),
    ).toBeInTheDocument()
  })

  it('renders the controls panel', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', { name: 'Controls' }),
    ).toBeInTheDocument()
  })

  it('shows NOOP when no keyboard input is active', () => {
    render(<App />)

    expect(screen.getByText('NOOP')).toBeInTheDocument()
  })
})
