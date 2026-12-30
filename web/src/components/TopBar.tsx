import { useState } from 'react'
import { currentTheme, setTheme } from '../browser/theme'
import { Icon } from './Icon'

export function TopBar() {
  const [theme, change] = useState(currentTheme)
  const next = theme === 'dark' ? 'light' : 'dark'
  return (
    <header className="topbar">
      <a className="brand glass" href="/">
        <svg viewBox="0 0 40 24" aria-hidden="true">
          <path className="wave-seed" d="M0 24V13C5 1 9 1 14 13s9 10 13 1 8-10 13-4v14z" />
          <path className="wave-match" d="M0 24V17C5 6 10 5 16 15s9 8 13 0 7-6 11-1v10z" />
        </svg>
        Cosine
      </a>
      <nav className="glass">
        <a href="#how">How it works</a>
        <button type="button" aria-label={`Switch to ${next} theme`} onClick={() => { setTheme(next); change(next) }}>
          <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
        </button>
      </nav>
    </header>
  )
}
