import { useState } from 'react'
import { bpm, type CatalogWithRaw } from '../engine/catalog'
import { explain, type Match } from '../engine/recommend'
import { Wave } from './Wave'

interface Props {
  catalog: CatalogWithRaw
  matches: Match[]
  severalSongs: boolean
  playing: number | null
  canAdd: boolean
  onPlay: (row: number) => void
  onAdd: (row: number) => void
}

export function Results({ catalog, matches, severalSongs, playing, canAdd, onPlay, onAdd }: Props) {
  return (
    <section className="results" aria-labelledby="results-title">
      <div className="results-head">
        <h2 id="results-title">{matches.length} matches</h2>
        <CopyButton label="Copy songs" text={() => matches.map((m) => `https://open.spotify.com/track/${catalog.id[m.row]}`).join('\n')} />
        <CopyButton label="Copy link to this mix" text={() => location.href} />
      </div>
      <p className="legend">
        <span className="key-seed">Your song</span> <span className="key-match">The match</span>{' '}
        <span className="key-both">Where they agree</span>{' '}
        <b>The smaller the angle, the closer the match.</b>
      </p>
      <ol>
        {matches.map(({ row, degrees, closest }) => (
          <li key={row} className={playing === row ? 'is-playing' : undefined}>
            <button type="button" className="play" aria-pressed={playing === row}
              aria-label={`Play ${catalog.name[row]} by ${catalog.artist[row]}`} onClick={() => onPlay(row)}>
              <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2l10 6-10 6z" /></svg>
            </button>
            <div className="song">
              <strong>{catalog.name[row]}</strong>
              <span>{catalog.artist[row]}</span>
              <small>
                {explain(catalog, closest, row)}. {bpm(catalog, row)}{'\u00a0'}BPM.
                {severalSongs && ` Picked for ${catalog.name[closest]}.`}
              </small>
            </div>
            <Wave catalog={catalog} seed={closest} match={row} />
            <span className="angle">{degrees}<i>°</i><span className="sr"> apart</span></span>
            <button type="button" className="add" disabled={!canAdd} aria-label={`Add ${catalog.name[row]} to your songs`} onClick={() => onAdd(row)}>
              Add
            </button>
          </li>
        ))}
      </ol>
    </section>
  )
}

function CopyButton({ label, text }: { label: string; text: () => string }) {
  const [state, setState] = useState('')
  return (
    <button type="button" className="text" onClick={async () => {
      try {
        await navigator.clipboard.writeText(text())
        setState('Copied')
      } catch {
        setState('Copying is blocked in this browser')
      }
      setTimeout(() => setState(''), 2500)
    }}>
      <span aria-live="polite">{state || label}</span>
    </button>
  )
}
