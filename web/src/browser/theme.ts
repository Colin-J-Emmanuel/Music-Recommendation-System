export type Theme = 'light' | 'dark'
const KEY = 'cosine-theme'

/** index.html sets this before first paint, so the page never flashes. */
export const currentTheme = (): Theme => (document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light')

export function setTheme(theme: Theme) {
  document.documentElement.dataset.theme = theme
  try {
    localStorage.setItem(KEY, theme)
  } catch {
    // Storage can be blocked. The choice then lasts until the page closes.
  }
}
