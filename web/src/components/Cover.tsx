import { useEffect, useState } from 'react'
import type { CatalogWithRaw } from '../engine/catalog'
import { findCover } from '../browser/cover'
import { Wave } from './Wave'

// Dragging a slider replaces the list many times a second. Waiting a moment
// means only the covers that stay on screen are ever asked for.
const SETTLE_MS = 180

/** The album cover, shown whole as Spotify asks, over the song's own wave. */
export function Cover({ catalog, row }: { catalog: CatalogWithRaw; row: number }) {
  const id = catalog.id[row]
  const [cover, setCover] = useState<{ id: string; url: string } | null>(null)
  const [shown, setShown] = useState('')

  useEffect(() => {
    let live = true
    const timer = setTimeout(async () => {
      const url = await findCover(id)
      if (live && url) setCover({ id, url })
    }, SETTLE_MS)
    return () => {
      live = false
      clearTimeout(timer)
    }
  }, [id])

  const url = cover?.id === id ? cover.url : null
  return (
    <span className="cover">
      <Wave catalog={catalog} match={row} />
      {url && (
        <img src={url} alt="" width="300" height="300" className={shown === url ? 'is-in' : undefined}
          onLoad={() => setShown(url)} onError={() => setCover(null)} />
      )}
    </span>
  )
}
