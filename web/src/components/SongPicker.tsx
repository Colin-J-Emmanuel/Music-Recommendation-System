import { useDeferredValue, useId, useMemo, useState, type ClipboardEvent, type KeyboardEvent } from 'react'
import type { CatalogWithRaw } from '../engine/catalog'
import { buildIndex, search, trackIds } from '../engine/search'
import { Cover } from './Cover'
import { Icon } from './Icon'

export const MAX_SONGS = 12

interface Props {
  catalog: CatalogWithRaw
  songs: number[]
  onChange: (songs: number[]) => void
}

export function SongPicker({ catalog, songs, onChange }: Props) {
  const index = useMemo(() => buildIndex(catalog), [catalog])
  const [query, setQuery] = useState('')
  const [active, setActive] = useState(0)
  const [open, setOpen] = useState(false)
  const [note, setNote] = useState('')
  const listId = useId()
  const deferred = useDeferredValue(query)
  const found = useMemo(() => search(index, deferred), [index, deferred])
  const full = songs.length >= MAX_SONGS
  const showing = open && query.trim() !== ''

  function add(rows: number[]) {
    onChange([...new Set([...songs, ...rows])].slice(0, MAX_SONGS))
    setQuery('')
    setActive(0)
  }

  function choose(row: number) {
    add([row])
    setNote(`Added ${catalog.name[row]}.`)
  }

  function paste(event: ClipboardEvent) {
    const ids = trackIds(event.clipboardData.getData('text'))
    if (ids.length === 0) return
    event.preventDefault()
    const rows = ids.flatMap((id) => catalog.rowById.get(id) ?? [])
    const fresh = rows.filter((row) => !songs.includes(row))
    const room = MAX_SONGS - songs.length
    const added = Math.min(fresh.length, room)
    add(rows)
    const missing = ids.length - rows.length
    const parts = [added ? `Added ${added} of ${ids.length} pasted ${ids.length === 1 ? 'song' : 'songs'}.` : 'Nothing added.']
    if (missing) parts.push(`${missing} ${missing === 1 ? 'is' : 'are'} not in this catalog; try searching by title.`)
    if (fresh.length > room) parts.push(`The limit is ${MAX_SONGS}.`)
    if (rows.length > fresh.length) parts.push(`${rows.length - fresh.length} already chosen.`)
    setNote(parts.join(' '))
  }

  function keys(event: KeyboardEvent) {
    if (event.key === 'Escape') setOpen(false)
    if (!showing || found.length === 0) return
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault()
      const step = event.key === 'ArrowDown' ? 1 : -1
      setActive((active + step + found.length) % found.length)
    } else if (event.key === 'Enter') {
      event.preventDefault()
      choose(found[Math.min(active, found.length - 1)])
    }
  }

  return (
    <section className="picker" aria-labelledby="picker-title">
      <h2 id="picker-title" className="sr">Your songs</h2>
      <div className="search" onBlur={(e) => !e.currentTarget.contains(e.relatedTarget) && setOpen(false)}>
        <Icon name="search" />
        <input
          type="search"
          role="combobox"
          aria-label="Search for a song or artist, or paste Spotify links"
          aria-expanded={showing}
          aria-controls={listId}
          aria-autocomplete="list"
          aria-activedescendant={showing && found.length ? `${listId}-${Math.min(active, found.length - 1)}` : undefined}
          placeholder={full ? `${MAX_SONGS} songs is the limit` : 'Add a song, artist or Spotify link'}
          disabled={full}
          value={query}
          onChange={(e) => {
            setQuery(e.target.value)
            setActive(0)
            setOpen(true)
            setNote('')
          }}
          onFocus={() => setOpen(true)}
          onKeyDown={keys}
          onPaste={paste}
          autoComplete="off"
          spellCheck={false}
        />
        {showing && (
          <ul id={listId} role="listbox" aria-label="Songs found" className="options">
            {found.map((row, i) => (
              <li
                key={row}
                id={`${listId}-${i}`}
                role="option"
                aria-selected={i === active}
                onPointerDown={(e) => e.preventDefault()}
                onPointerEnter={() => setActive(i)}
                onClick={() => choose(row)}
              >
                <span>{catalog.name[row]}</span>
                <small>{catalog.artist[row]}</small>
              </li>
            ))}
            {found.length === 0 && deferred === query && (
              <li className="none">No match. The catalog holds {catalog.meta.count.toLocaleString('en-US')} songs, most from before 2023.</li>
            )}
          </ul>
        )}
      </div>
      <p className="note" role="status">{note}</p>
      <ul className="chosen">
        {songs.map((row) => (
          <li key={row}>
            <Cover catalog={catalog} row={row} />
            <span className="chip-text">
              <strong>{catalog.name[row]}</strong>
              <small>{catalog.artist[row]}</small>
            </span>
            <button
              type="button"
              aria-label={`Remove ${catalog.name[row]}`}
              onClick={() => {
                onChange(songs.filter((s) => s !== row))
                setNote(`Removed ${catalog.name[row]}.`)
              }}
            >
              <Icon name="close" />
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
