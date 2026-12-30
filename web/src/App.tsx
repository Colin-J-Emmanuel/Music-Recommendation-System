import { useCallback, useEffect, useMemo, useState } from 'react'
import { Results } from './components/Results'
import { MAX_SONGS, SongPicker } from './components/SongPicker'
import { Story } from './components/Story'
import { Tuning } from './components/Tuning'
import { Wave } from './components/Wave'
import { loadCatalog, type CatalogWithRaw } from './engine/catalog'
import { DEFAULTS, recommend } from './engine/recommend'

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
      <header className="top">
        <h1>Cosine</h1>
        <p>Pick songs you love. Get twenty more that sound like them.</p>
      </header>
      {catalog ? (
        <Mixer catalog={catalog} />
      ) : (
        <main className="waiting" aria-busy={!failed}>
          {failed ? (
            <>
              <p role="alert">The song catalog did not load. Check your connection, then try again.</p>
              <button type="button" className="solid" onClick={load}>Try again</button>
            </>
          ) : (
            <p role="status">Loading the song catalog…</p>
          )}
        </main>
      )}
      <footer>
        <p>
          Made by <a href="https://github.com/Colin-J-Emmanuel">Colin J. Emmanuel</a>. The 2024 original was made with{' '}
          <a href="https://github.com/Just-Jaden">Jaden Hinton</a> and <a href="https://github.com/AnyaJajodia">Anya Jajodia</a>.{' '}
          <a href={REPO}>Read the code</a>.
        </p>
        <p>Song data comes from public Kaggle datasets. Not affiliated with Spotify.</p>
      </footer>
    </>
  )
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

  return (
    <main className={playing === null ? undefined : 'has-player'}>
      <Wave catalog={catalog} seed={matches[0]?.closest} match={matches[0]?.row} className="banner" />
      <div className="desk">
        <div className="controls">
          <SongPicker catalog={catalog} songs={songs} onChange={change} />
          <Tuning options={options} onChange={setOptions} />
        </div>
        {songs.length > 0 ? (
          <Results catalog={catalog} matches={matches} severalSongs={songs.length > 1} playing={playing}
            canAdd={songs.length < MAX_SONGS} onPlay={setPlaying} onAdd={(row) => change([...songs, row])} />
        ) : (
          <section className="empty">
            <h2>Start with one song</h2>
            <p>Search for one, or begin with one of these.</p>
            <ul>
              {catalog.team.filter((r) => !catalog.estimated.includes(r)).slice(0, 8).map((row) => (
                <li key={row}>
                  <button type="button" className="solid" onClick={() => change([row])}>
                    {catalog.name[row]} <small>{catalog.artist[row]}</small>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
      </div>
      <Story catalog={catalog} />
      {playing !== null && (
        <aside className="player" aria-label="Player">
          <iframe key={playing} title={`${catalog.name[playing]} on Spotify`} height="80"
            src={`https://open.spotify.com/embed/track/${catalog.id[playing]}`} allow="autoplay; clipboard-write; encrypted-media" />
          <button type="button" className="icon" aria-label="Close player" onClick={() => setPlaying(null)}>
            <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 3l10 10M13 3L3 13" /></svg>
          </button>
        </aside>
      )}
    </main>
  )
}
