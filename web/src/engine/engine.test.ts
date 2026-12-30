import { readFileSync } from 'node:fs'
import { beforeAll, describe, expect, it } from 'vitest'
import { assemble, bpm, type CatalogWithRaw } from './catalog'
import cases from './parity.fixture.json'
import { DEFAULTS, explain, recommend, scoreAgainst } from './recommend'
import { buildIndex, search, trackIds } from './search'

const file = (name: string) => readFileSync(new URL(`../../public/catalog/${name}`, import.meta.url))
const bytes = (name: string) => new Uint8Array(file(name)).buffer
const json = (name: string) => JSON.parse(file(name).toString())

let catalog: CatalogWithRaw
let billie: number
beforeAll(() => {
  catalog = assemble(json('meta.json'), json('tracks.json'), bytes('sound.bin'), bytes('scene.bin'))
  billie = catalog.rowById.get('4RVwu0g32PAqgUiJoXsdF8')!
})

describe('scoring', () => {
  it('agrees with the Python pipeline', () => {
    for (const c of cases) {
      const scores = scoreAgainst(catalog, c.seed, DEFAULTS)
      c.probe.forEach((row, i) => expect(scores[row]).toBeCloseTo(c.score[i], 4))
    }
  })
  it('gives a song an angle of zero with itself', () => {
    expect(scoreAgainst(catalog, billie, DEFAULTS)[billie]).toBeCloseTo(1, 5)
  })
})

describe('recommend', () => {
  it('returns nothing when no song is chosen', () => expect(recommend(catalog, [])).toEqual([]))
  it('never returns silence, the 2024 failure', () => {
    for (const m of recommend(catalog, [billie])) {
      expect(bpm(catalog, m.row)).toBeGreaterThan(30)
      expect(catalog.name[m.row]).not.toMatch(/white noise|silent|pause track/i)
    }
  })
  it('leaves out the chosen songs and caps each artist at two', () => {
    const seeds = catalog.team.slice(0, 6)
    const rows = recommend(catalog, seeds).map((m) => m.row)
    expect(rows).toHaveLength(20)
    expect(rows.filter((r) => seeds.includes(r))).toEqual([])
    const counts = new Map<string, number>()
    for (const r of rows) {
      const a = catalog.artist[r].split(', ')[0]
      counts.set(a, (counts.get(a) ?? 0) + 1)
    }
    expect(Math.max(...counts.values())).toBeLessThanOrEqual(2)
  })
  it('gives every chosen song a fair share of the list', () => {
    const vienna = catalog.name.indexOf('Vienna')
    const essence = catalog.name.indexOf('Essence (feat. Tems)')
    const near = recommend(catalog, [vienna, essence]).filter((m) => m.closest === vienna)
    expect(near).toHaveLength(10)
  })
  it('works for a song whose artist has no genre data', () => {
    const row = catalog.name.indexOf('Insecure')
    expect(recommend(catalog, [row], { ...DEFAULTS, sceneWeight: 1 })[0].score).toBeGreaterThan(0.5)
  })
  it('moves results the way the tempo slider points', () => {
    const mean = (tempo: number) => {
      const found = recommend(catalog, [billie], { ...DEFAULTS, nudge: { energy: 0, valence: 0, tempo } })
      return found.reduce((s, m) => s + bpm(catalog, m.row), 0) / found.length
    }
    expect(mean(2)).toBeGreaterThan(mean(-2) + 10)
  })
  it('explains a match in words', () => {
    const [m] = recommend(catalog, [billie])
    expect(explain(catalog, billie, m.row)).toMatch(/^[A-Z]/)
  })
})

describe('search', () => {
  it('ignores accents, case and word order', () => {
    const index = buildIndex({ name: ['Déjà Vu', 'Other'], artist: ['Beyoncé', 'X'] })
    expect(search(index, 'BEYONCE deja')).toEqual([0])
  })
  it('returns nothing for blank or unknown text', () => {
    const index = buildIndex(catalog)
    expect(search(index, '   ')).toEqual([])
    expect(search(index, 'zzqqxxy')).toEqual([])
  })
  it('reads ids from pasted links and URIs', () => {
    const id = '4RVwu0g32PAqgUiJoXsdF8'
    expect(trackIds(`https://open.spotify.com/track/${id}?si=1\nspotify:track:${id}`)).toEqual([id])
    expect(trackIds('https://open.spotify.com/album/abc')).toEqual([])
  })
})

it('rejects catalog files that do not belong together', () => {
  expect(() => assemble(json('meta.json'), json('tracks.json'), new ArrayBuffer(8), bytes('scene.bin'))).toThrow()
})
