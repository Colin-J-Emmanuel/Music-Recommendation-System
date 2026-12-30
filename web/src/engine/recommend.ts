import { zScores, type CatalogWithRaw } from './catalog'

export interface Options {
  /** 0 ranks on sound alone, 1 on scene alone. */
  sceneWeight: number
  /** Shifts, in standard deviations, applied to what we search for. */
  nudge: { energy: number; valence: number; tempo: number }
  count: number
}

export const DEFAULTS: Options = { sceneWeight: 0.5, nudge: { energy: 0, valence: 0, tempo: 0 }, count: 20 }

export interface Match {
  row: number
  score: number
  /** The angle whose cosine is the score. 0° means identical. */
  degrees: number
  /** The chosen song this one sits closest to. */
  closest: number
}

const MAX_PER_ARTIST = 2
/** Similarity of every track to one chosen song. */
export function scoreAgainst(catalog: CatalogWithRaw, seed: number, options: Options): Float32Array {
  const { sound, sceneVectors, scene, meta } = catalog
  const dims = meta.features.length
  const sceneDims = meta.sceneDims

  const target = zScores(catalog, seed)
  for (const [feature, shift] of Object.entries(options.nudge)) {
    target[meta.features.indexOf(feature)] += shift
  }
  const length = Math.hypot(...target) || 1
  for (let d = 0; d < dims; d++) target[d] /= length

  const seedScene = scene[seed] * sceneDims
  const known = sceneVectors.subarray(seedScene, seedScene + sceneDims).some((v) => v !== 0)
  const w = known ? options.sceneWeight : 0

  // Tracks share scene vectors, so work each one out once.
  const sceneScore = new Float32Array(sceneVectors.length / sceneDims)
  if (w > 0) {
    for (let i = 0; i < sceneScore.length; i++) {
      let dot = 0
      for (let d = 0; d < sceneDims; d++) dot += sceneVectors[i * sceneDims + d] * sceneVectors[seedScene + d]
      sceneScore[i] = dot
    }
  }

  const out = new Float32Array(meta.count)
  for (let row = 0; row < meta.count; row++) {
    let dot = 0
    for (let d = 0; d < dims; d++) dot += sound[row * dims + d] * target[d]
    out[row] = (1 - w) * dot + w * sceneScore[scene[row]]
  }
  return out
}

const leadArtist = (catalog: CatalogWithRaw, row: number) => catalog.artist[row].split(', ')[0]
const bareTitle = (name: string) => name.toLowerCase().replace(/\s*[([-].*$/, '').trim() || name.toLowerCase()

export function recommend(catalog: CatalogWithRaw, seeds: number[], options: Options = DEFAULTS): Match[] {
  if (seeds.length === 0) return []
  // Each chosen song gets its own ranking and they take turns picking. Averaging
  // a rap song and a piano ballad describes music that nobody asked for, and one
  // pooled ranking lets the song with the tightest neighbours take every place.
  const rankings = seeds.map((seed) => {
    const scores = scoreAgainst(catalog, seed, options)
    const order = Array.from({ length: catalog.meta.count }, (_, row) => row).sort((a, b) => scores[b] - scores[a])
    return { seed, scores, order, next: 0 }
  })

  const chosen = new Set(seeds)
  const titles = new Set(seeds.map((s) => bareTitle(catalog.name[s])))
  const perArtist = new Map<string, number>()
  const out: Match[] = []

  const pick = (ranking: (typeof rankings)[number]): boolean => {
    while (ranking.next < ranking.order.length) {
      const row = ranking.order[ranking.next++]
      const title = bareTitle(catalog.name[row])
      const artist = leadArtist(catalog, row)
      const used = perArtist.get(artist) ?? 0
      // Remixes, live takes and covers of a song already shown are not discoveries.
      if (chosen.has(row) || titles.has(title) || used >= MAX_PER_ARTIST) continue
      titles.add(title)
      perArtist.set(artist, used + 1)
      const score = Math.min(1, Math.max(-1, ranking.scores[row]))
      out.push({ row, score, degrees: Math.round((Math.acos(score) * 180) / Math.PI), closest: ranking.seed })
      return true
    }
    return false
  }

  for (let turn = 0, dry = 0; out.length < options.count && dry < rankings.length; turn++) {
    dry = pick(rankings[turn % rankings.length]) ? 0 : dry + 1
  }
  return out.sort((a, b) => b.score - a.score)
}

interface Words {
  high?: string
  low?: string
  more: string
  less: string
}

const WORDS: Record<string, Words> = {
  danceability: { high: 'danceable', more: 'more danceable', less: 'less danceable' },
  energy: { high: 'energetic', low: 'calm', more: 'more energetic', less: 'calmer' },
  valence: { high: 'happy', low: 'sad', more: 'happier', less: 'sadder' },
  tempo: { high: 'fast', low: 'slow', more: 'faster', less: 'slower' },
  loudness: { high: 'loud', low: 'quiet', more: 'louder', less: 'quieter' },
  acousticness: { high: 'acoustic', low: 'electronic', more: 'more acoustic', less: 'less acoustic' },
  instrumentalness: { high: 'instrumental', more: 'more instrumental', less: 'more vocal' },
  speechiness: { high: 'wordy', more: 'wordier', less: 'less wordy' },
}

/** Say in words what two songs share and where they part. */
export function explain(catalog: CatalogWithRaw, seed: number, row: number): string {
  const a = zScores(catalog, seed)
  const b = zScores(catalog, row)
  const pairs = catalog.meta.features.map((feature, d) => ({
    feature,
    gap: b[d] - a[d],
    // Both songs have to stand out in the same direction for it to be shared.
    shared: a[d] * b[d] > 0 ? Math.min(Math.abs(a[d]), Math.abs(b[d])) : 0,
    word: WORDS[feature][a[d] > 0 ? 'high' : 'low'],
  }))
  const shared = pairs
    .filter((p) => p.word && p.shared >= 0.4)
    .sort((x, y) => y.shared - x.shared)
    .slice(0, 2)
  const widest = pairs
    .filter((p) => !shared.includes(p))
    .reduce((x, y) => (Math.abs(y.gap) > Math.abs(x.gap) ? y : x))
  const differs = Math.abs(widest.gap) >= 0.6 ? WORDS[widest.feature][widest.gap > 0 ? 'more' : 'less'] : ''
  if (shared.length) return `Both ${shared.map((p) => p.word).join(' and ')}${differs ? `; this one is ${differs}` : ''}`
  return differs ? `Close overall; this one is ${differs}` : 'Close on every measure'
}
