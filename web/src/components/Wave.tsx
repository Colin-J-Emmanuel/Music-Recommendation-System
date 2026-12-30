import { memo, useMemo, type CSSProperties } from 'react'
import { zScores, type CatalogWithRaw } from '../engine/catalog'

const W = 600
const H = 100

/**
 * A song drawn as a wave. Tempo sets how many crests there are, energy how tall
 * they are, danceability how strongly they pulse, valence how high the wave
 * rides, and an electronic sound roughens the edge.
 */
function path(catalog: CatalogWithRaw, row: number): string {
  const z = zScores(catalog, row)
  const f = (name: string) => z[catalog.meta.features.indexOf(name)]
  const crests = 5 + f('tempo') * 1.2
  const height = 23 + f('energy') * 7
  const pulse = 0.28 + f('danceability') * 0.09
  const middle = 52 - f('valence') * 6
  const rough = Math.max(0, 0.12 - f('acousticness') * 0.1)
  let d = `M0 ${H}`
  for (let x = 0; x <= W; x += 4) {
    const t = (x / W) * Math.PI * 2
    const swell = 1 - pulse + pulse * Math.cos(t * 2)
    const y = middle - height * swell * (Math.cos(crests * t) + rough * Math.cos(crests * 3 * t))
    d += `L${x} ${y.toFixed(1)}`
  }
  return `${d}L${W} ${H}Z`
}

// Setting the shape in CSS as well lets browsers that can animate it do so, and
// one wave then flows into the next. The rest just switch.
const shape = (d: string) => ({ d: `path("${d}")` }) as CSSProperties

interface Props {
  catalog: CatalogWithRaw
  seed?: number
  match?: number
  className?: string
}

/** Chosen song in pink, match in blue. Where they agree the colours combine. */
export const Wave = memo(function Wave({ catalog, seed, match, className = '' }: Props) {
  const pink = useMemo(() => (seed === undefined ? '' : path(catalog, seed)), [catalog, seed])
  const blue = useMemo(() => (match === undefined ? '' : path(catalog, match)), [catalog, match])
  return (
    <svg className={`wave ${className}`} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">
      {pink && <path className="wave-seed" d={pink} style={shape(pink)} />}
      {blue && <path className="wave-match" d={blue} style={shape(blue)} />}
    </svg>
  )
})
