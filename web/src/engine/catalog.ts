export interface Evaluation {
  queries: number
  genreAt10: { random: number; legacy: number; sound: number }
  collaboratorAt10: { random: number; legacy: number; sound: number; blend: number }
  legacyShowcase: { name: string; artist: string; tempo: number }[]
}

export interface Meta {
  count: number
  features: string[]
  mean: number[]
  std: number[]
  soundScale: number
  sceneDims: number
  genreCount: number
  sceneEnergyKept: number
  evaluation: Evaluation
}

export interface Tracks {
  id: string[]
  name: string[]
  artist: string[]
  scene: number[]
  team: number[]
  estimated: number[]
}

/** Every track is a row number. Rows are ordered most popular first. */
export interface Catalog extends Tracks {
  meta: Meta
  /** count × features, unit length per row, so a dot product is a cosine. */
  sound: Float32Array
  /** distinct scene vectors × sceneDims, unit length or all zero. */
  sceneVectors: Float32Array
  rowById: Map<string, number>
}

export function toUnitRows(bytes: Int8Array, dims: number): Float32Array {
  const out = new Float32Array(bytes.length)
  for (let start = 0; start < bytes.length; start += dims) {
    let sum = 0
    for (let d = 0; d < dims; d++) sum += bytes[start + d] ** 2
    if (sum === 0) continue
    const length = Math.sqrt(sum)
    for (let d = 0; d < dims; d++) out[start + d] = bytes[start + d] / length
  }
  return out
}

export type CatalogWithRaw = Catalog & { soundBytes: Int8Array }

export function assemble(meta: Meta, tracks: Tracks, sound: ArrayBuffer, scene: ArrayBuffer): CatalogWithRaw {
  const dims = meta.features.length
  if (sound.byteLength !== meta.count * dims || tracks.id.length !== meta.count) {
    throw new Error('Catalog files do not match each other')
  }
  const soundBytes = new Int8Array(sound)
  return {
    ...tracks,
    meta,
    soundBytes,
    sound: toUnitRows(soundBytes, dims),
    sceneVectors: toUnitRows(new Int8Array(scene), meta.sceneDims),
    rowById: new Map(tracks.id.map((id, row) => [id, row])),
  }
}

export async function loadCatalog(base = '/catalog'): Promise<CatalogWithRaw> {
  const get = async (file: string) => {
    const response = await fetch(`${base}/${file}`)
    if (!response.ok) throw new Error(`${file} returned ${response.status}`)
    return response
  }
  const [meta, tracks, sound, scene] = await Promise.all([
    get('meta.json').then((r) => r.json() as Promise<Meta>),
    get('tracks.json').then((r) => r.json() as Promise<Tracks>),
    get('sound.bin').then((r) => r.arrayBuffer()),
    get('scene.bin').then((r) => r.arrayBuffer()),
  ])
  return assemble(meta, tracks, sound, scene)
}

/** Feature values as standard deviations from the catalog average. */
export function zScores(catalog: CatalogWithRaw, row: number): number[] {
  const dims = catalog.meta.features.length
  return Array.from({ length: dims }, (_, d) => catalog.soundBytes[row * dims + d] / catalog.meta.soundScale)
}

export function bpm(catalog: CatalogWithRaw, row: number): number {
  const t = catalog.meta.features.indexOf('tempo')
  return Math.round(2 ** (zScores(catalog, row)[t] * catalog.meta.std[t] + catalog.meta.mean[t]))
}
