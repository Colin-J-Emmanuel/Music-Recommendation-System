import { useMemo } from 'react'
import { bpm, type CatalogWithRaw } from '../engine/catalog'
import { recommend } from '../engine/recommend'
import { Cover } from './Cover'

const HAPPIER = '4RVwu0g32PAqgUiJoXsdF8'

export function Story({ catalog }: { catalog: CatalogWithRaw }) {
  const { evaluation: ev, count, genreCount, sceneDims } = catalog.meta
  const now = useMemo(() => recommend(catalog, [catalog.rowById.get(HAPPIER)!]).slice(0, 5), [catalog])
  const rows = [
    ['Picked at random', ev.collaboratorAt10.random],
    ['The 2024 version', ev.collaboratorAt10.legacy],
    ['Sound only', ev.collaboratorAt10.sound],
    ['Sound and genre', ev.collaboratorAt10.blend],
  ] as const
  const top = Math.max(...rows.map((r) => r[1]))
  return (
    <section className="story" id="how" aria-labelledby="story-title">
      <h2 id="story-title">The first version recommended silence</h2>
      <p className="lead">
        This began as a linear algebra project at Columbia in 2024. Asked for songs like Billie Eilish’s “Happier
        Than Ever”, that version answers with white noise and blank tracks.
      </p>
      <div className="versus">
        <div>
          <h3>What it said in 2024</h3>
          <ol>{ev.legacyShowcase.map((s, i) => (
              <li key={i}>
                <span className="cover flat" />
                <span><strong>{s.name}</strong><br />{s.artist.split(', ')[0]}, {s.tempo} BPM</span>
              </li>
            ))}</ol>
        </div>
        <div>
          <h3>What it says now</h3>
          <ol>{now.map((m) => (
              <li key={m.row}>
                <Cover catalog={catalog} row={m.row} />
                <span><strong>{catalog.name[m.row]}</strong><br />{catalog.artist[m.row]}, {bpm(catalog, m.row)} BPM</span>
              </li>
            ))}</ol>
        </div>
      </div>
      <div className="columns">
        <div>
          <h3>What went wrong</h3>
          <p>
            Every song was a point in space, and matches were the points in the same direction. But the catalog was
            measured on one scale and the chosen song on another, so the two directions had little to do with each
            other. Sad, slow songs pointed straight at the tracks where every measurement is zero.
          </p>
        </div>
        <div>
          <h3>How it works now</h3>
          <p>
            Each of {count.toLocaleString('en-US')} songs gets eight sound measurements, such as tempo, mood and how
            acoustic it is, all on one scale. Each artist also gets a genre profile, squeezed from {genreCount} genres
            to {sceneDims} numbers with singular value decomposition. The angle between two songs is the match: 0° is
            identical.
          </p>
        </div>
        <div>
          <h3>Is it better?</h3>
          <p>
            Nobody’s listening history is involved, so there is no perfect score. This test asks how often a top-ten
            pick is by someone who has recorded with the original artist, over {ev.queries.toLocaleString('en-US')} songs.
          </p>
          <table className="bars">
            <caption className="sr">Share of top-ten picks by a past collaborator</caption>
            <tbody>
              {rows.map(([name, value]) => (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td><i style={{ width: `${(value / top) * 100}%` }} /><b>{(value * 100).toFixed(1)}%</b></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  )
}
