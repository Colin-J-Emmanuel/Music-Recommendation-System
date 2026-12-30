import { useCallback, useEffect, useMemo, useState } from 'react'
import { Cover } from './components/Cover'
import { Icon } from './components/Icon'
import { Grid, Pair } from './components/Matches'
import { MAX_SONGS, SongPicker } from './components/SongPicker'
import { Story } from './components/Story'
import { TopBar } from './components/TopBar'
import { Tuning } from './components/Tuning'
import { loadCatalog, type CatalogWithRaw } from './engine/catalog'
import { DEFAULTS, recommend } from './engine/recommend'
import { coverColour, type Rgb } from './browser/cover'

const REPO = 'https://github.com/Colin-J-Emmanuel/Music-Recommendation-System'
const OPENING_SONG = '5FG7Tl93LdH117jEKYl3Cm' // Essence, Wizkid and Tems

export default function App() {
  const [catalog, setCatalog] = useState<CatalogWithRaw | null>(null)
  const [failed, setFailed] = useState(false)
  const load = useCallback(() => {
    setFailed(false)
    loadCatalog().then(setCatalog, (error) => {
      console.error(error)
      setFailed(true)
    })
  }, [])
  useEffect(load, [load])

  return (
    <>
      <TopBar />
      {catalog ? (
        <Mixer catalog={catalog} />
      ) : (
        <main aria-busy={!failed}>
          <div className="intro">
            <Headline />
            {failed ? (
              <div className="notice surface">
                <p role="alert">The song catalog did not load. Check your connection, then try again.</p>
                <button type="button" className="solid" onClick={load}>Try again</button>
              </div>
            ) : (
              <p className="notice surface" role="status">Loading the song catalog…</p>
            )}
          </div>
          {!failed && <div className="skeleton" aria-hidden="true"><i /><i /></div>}
        </main>
      )}
      <footer>
        <p>
          Made by <a href="https://github.com/Colin-J-Emmanuel">Colin J. Emmanuel</a>. The 2024 original was made with{' '}
          <a href="https://github.com/Just-Jaden">Jaden Hinton</a> and <a href="https://github.com/AnyaJajodia">Anya Jajodia</a>.{' '}
          <a href={REPO}>Read the code</a>.
        </p>
        <p>Song data comes from public Kaggle datasets. Covers and playback come from Spotify, which is not affiliated with this site.</p>
      </footer>
    </>
  )
}

const Headline = () => <h1>Pick songs you love. Get twenty more that sound like them.</h1>

/** Tint the page with the main colour of a song's cover. */
function useTint(id: string | undefined) {
  useEffect(() => {
    let live = true
    const root = document.documentElement.style
    const paint = (colour: Rgb | null) => {
      if (!live) return
      if (colour) root.setProperty('--tint', `rgb(${colour.join(' ')})`)
      else root.removeProperty('--tint')
    }
    if (id) coverColour(id).then(paint)
    else paint(null)
    return () => {
      live = false
    }
  }, [id])
}

function songsFromUrl(catalog: CatalogWithRaw): number[] {
  const given = new URLSearchParams(location.search).get('songs')
  if (given === null) return [catalog.rowById.get(OPENING_SONG) ?? catalog.team[0] ?? 0]
  return [...new Set(given.split(',').flatMap((id) => catalog.rowById.get(id) ?? []))].slice(0, MAX_SONGS)
}

function Mixer({ catalog }: { catalog: CatalogWithRaw }) {
  const [songs, setSongs] = useState(() => songsFromUrl(catalog))
  const [options, setOptions] = useState(DEFAULTS)
  const [playing, setPlaying] = useState<number | null>(null)
  const matches = useMemo(() => recommend(catalog, songs, options), [catalog, songs, options])

  function change(next: number[]) {
    setSongs(next)
    const ids = next.map((row) => catalog.id[row]).join(',')
    history.replaceState(null, '', `?songs=${ids}`)
  }

  useTint(matches[0] && catalog.id[matches[0].closest])

  const actions = {
    playing,
    canAdd: songs.length < MAX_SONGS,
    onPlay: setPlaying,
    onAdd: (row: number) => change([...songs, row]),
  }

  return (
    <main className={playing === null ? undefined : 'has-player'}>
      <div className="intro">
        <Headline />
        <SongPicker catalog={catalog} songs={songs} onChange={change} />
      </div>
      {matches.length > 0 ? (
        <>
          <Pair catalog={catalog} match={matches[0]} {...actions} />
          <Tuning options={options} onChange={setOptions} />
          <Grid catalog={catalog} matches={matches.slice(1)} all={matches} severalSongs={songs.length > 1} {...actions} />
        </>
      ) : (
        <section className="more">
          <div className="more-head"><h2>Start with one of these, or search for your own</h2></div>
          <ul className="grid starters">
            {catalog.team.filter((r) => !catalog.estimated.includes(r)).slice(0, 10).map((row) => (
              <li key={row}>
                <button type="button" onClick={() => change([row])}>
                  <Cover catalog={catalog} row={row} />
                  <strong>{catalog.name[row]}</strong>
                  <small>{catalog.artist[row]}</small>
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
      <Story catalog={catalog} />
      {playing !== null && (
        <aside className="player glass" aria-label="Player">
          <iframe key={playing} title={`${catalog.name[playing]} on Spotify`} height="80"
            src={`https://open.spotify.com/embed/track/${catalog.id[playing]}`} allow="autoplay; clipboard-write; encrypted-media" />
          <button type="button" className="round" aria-label="Close player" onClick={() => setPlaying(null)}><Icon name="close" /></button>
        </aside>
      )}
    </main>
  )
}
