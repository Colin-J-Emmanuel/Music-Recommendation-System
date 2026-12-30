import { useState } from 'react'
import { bpm, type CatalogWithRaw } from '../engine/catalog'
import { explain, type Match } from '../engine/recommend'
import { Cover } from './Cover'
import { Icon } from './Icon'
import { Wave } from './Wave'

export interface Actions {
  /** The song in the player, and whether it is making sound right now. */
  playing: number | null
  sounding: boolean
  canAdd: boolean
  onPlay: (row: number) => void
  onAdd: (row: number) => void
}

interface OneProps extends Actions {
  catalog: CatalogWithRaw
  match: Match
}

const spotify = (id: string) => `https://open.spotify.com/track/${id}`

/** The closest match of all, side by side with the song it was picked for. */
export function Pair({ catalog, match, ...actions }: OneProps) {
  const { row, closest, degrees } = match
  const on = actions.playing === row && actions.sounding
  return (
    <section className="pair" aria-labelledby="pair-title">
      <h2 id="pair-title" className="sr">Closest match</h2>
      <div className="pair-songs">
        <div className="pair-song">
          <Cover catalog={catalog} row={closest} />
          <div>
            <p className="dot-seed">You picked</p>
            <h3>{catalog.name[closest]}</h3>
            <p>{catalog.artist[closest]}</p>
          </div>
        </div>
        <p className="pair-angle">
          <b>{degrees}<i>°</i></b>
          <span>apart</span>
        </p>
        <div className="pair-song pair-match">
          <Cover catalog={catalog} row={row} />
          <div>
            <p className="dot-match">Closest match</p>
            <h3>{catalog.name[row]}</h3>
            <p>{catalog.artist[row]}</p>
            <div className="pair-actions">
              <button type="button" className="solid" data-on={on} onClick={() => actions.onPlay(row)}>
                <Icon name={on ? 'pause' : 'play'} />{on ? 'Pause' : 'Play'}
              </button>
              <button type="button" className="quiet" disabled={!actions.canAdd} onClick={() => actions.onAdd(row)}>
                <Icon name="plus" />Add
              </button>
            </div>
          </div>
        </div>
      </div>
      <Wave catalog={catalog} seed={closest} match={row} className="pair-wave" />
      <p className="pair-why">
        {explain(catalog, closest, row)}. In the waves, taller means more energy, more crests means faster, and{' '}
        <span className="dot-both">this colour</span> is where the two songs agree.
      </p>
    </section>
  )
}

interface GridProps extends Actions {
  catalog: CatalogWithRaw
  matches: Match[]
  /** Everything found, including the pair above, for copying. */
  all: Match[]
  severalSongs: boolean
}

export function Grid({ catalog, matches, all, severalSongs, ...actions }: GridProps) {
  return (
    <section className="more" aria-labelledby="more-title">
      <div className="more-head">
        <h2 id="more-title">{matches.length} more, closest first</h2>
        <CopyButton icon="copy" label="Copy songs" text={() => all.map((m) => spotify(catalog.id[m.row])).join('\n')} />
        <CopyButton icon="link" label="Share this mix" text={() => location.href} />
      </div>
      <ol className="grid">
        {matches.map((match) => (
          <Card key={match.row} catalog={catalog} match={match} severalSongs={severalSongs} {...actions} />
        ))}
      </ol>
    </section>
  )
}

function Card({ catalog, match, severalSongs, playing, sounding, canAdd, onPlay, onAdd }: OneProps & { severalSongs: boolean }) {
  const { row, closest, degrees } = match
  const name = catalog.name[row]
  const inPlayer = playing === row
  const on = inPlayer && sounding
  return (
    <li className={inPlayer ? 'card is-playing' : 'card'}>
      <Cover catalog={catalog} row={row} />
      <Wave catalog={catalog} seed={closest} match={row} />
      <div className="card-text">
        <h3>{name}</h3>
        <p>{catalog.artist[row]}</p>
        <small>
          {explain(catalog, closest, row)}. {bpm(catalog, row)}{'\u00a0'}BPM.
          {severalSongs && ` For ${catalog.name[closest]}.`}
        </small>
      </div>
      <div className="card-actions">
        <button type="button" className="round solid" data-on={on} aria-label={`${on ? 'Pause' : 'Play'} ${name} by ${catalog.artist[row]}`} onClick={() => onPlay(row)}>
          <Icon name={on ? 'pause' : 'play'} />
        </button>
        <button type="button" className="round quiet" disabled={!canAdd} aria-label={`Add ${name} to your songs`} onClick={() => onAdd(row)}>
          <Icon name="plus" />
        </button>
        <span className="angle">{degrees}<i>°</i><span className="sr"> apart</span></span>
      </div>
    </li>
  )
}

function CopyButton({ label, icon, text }: { label: string; icon: 'copy' | 'link'; text: () => string }) {
  const [state, setState] = useState('')
  return (
    <button type="button" className="quiet" onClick={async () => {
      try {
        await navigator.clipboard.writeText(text())
        setState('Copied')
      } catch {
        setState('Copying is blocked here')
      }
      setTimeout(() => setState(''), 2500)
    }}>
      <Icon name={icon} /><span aria-live="polite">{state || label}</span>
    </button>
  )
}
