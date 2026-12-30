import type { Catalog } from './catalog'

export const normalise = (text: string) =>
  text.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim()

export interface SearchIndex {
  names: string[]
  artists: string[]
}

export const buildIndex = (catalog: Pick<Catalog, 'name' | 'artist'>): SearchIndex => ({
  names: catalog.name.map((n) => ` ${normalise(n)}`),
  artists: catalog.artist.map((a) => ` ${normalise(a)}`),
})

/** Every word typed must start a word in the title or artist. */
export function search(index: SearchIndex, query: string, limit = 8): number[] {
  const phrase = normalise(query)
  if (!phrase) return []
  const words = phrase.split(' ').map((w) => ` ${w}`)
  // Rows are already in popularity order, so each tier stays in that order.
  const tiers: number[][] = [[], [], []]
  for (let row = 0; row < index.names.length; row++) {
    const name = index.names[row]
    const artist = index.artists[row]
    if (!words.every((w) => name.includes(w) || artist.includes(w))) continue
    const tier = name === ` ${phrase}` || artist === ` ${phrase}` ? 0 : name.startsWith(` ${phrase}`) ? 1 : 2
    tiers[tier].push(row)
    if (tiers[0].length >= limit) break
  }
  return tiers.flat().slice(0, limit)
}

/** Track ids from pasted Spotify links or URIs, in order, without repeats. */
export const trackIds = (text: string): string[] => [
  ...new Set([...text.matchAll(/track[/:]([A-Za-z0-9]{22})/g)].map((m) => m[1])),
]
