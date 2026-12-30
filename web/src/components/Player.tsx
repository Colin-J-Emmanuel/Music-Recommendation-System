import { useEffect, useRef, useState } from 'react'
import { spotifyApi, type Controller } from '../browser/spotify'
import { Icon } from './Icon'

interface Props {
  id: string
  name: string
  /** Goes up by one each time the visitor asks to pause or resume. */
  toggles: number
  onSound: (sounding: boolean) => void
  onClose: () => void
}

export function Player({ id, name, toggles, onSound, onClose }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const controller = useRef<Controller | null>(null)
  const wanted = useRef(id)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let live = true
    // Spotify swaps the element it is given for its own frame, so React must
    // not own that element.
    const slot = document.createElement('div')
    box.current?.append(slot)
    const first = wanted.current
    spotifyApi().then(
      (api) => {
        if (!live) return
        api.createController(slot, { uri: `spotify:track:${first}`, width: '100%', height: 80 }, (made) => {
          if (!live) return made.destroy()
          controller.current = made
          // Fires after the first song and after every later loadUri. Some
          // browsers block this; Spotify's own play button still works there.
          made.addListener('ready', () => made.play())
          made.addListener('playback_update', (e) => live && onSound(!e.data.isPaused))
          if (wanted.current !== first) made.loadUri(`spotify:track:${wanted.current}`)
        })
      },
      () => live && setFailed(true),
    )
    return () => {
      live = false
      controller.current?.destroy()
      controller.current = null
      onSound(false)
    }
  }, [onSound])

  useEffect(() => {
    if (wanted.current === id) return
    wanted.current = id
    onSound(false)
    controller.current?.loadUri(`spotify:track:${id}`)
  }, [id, onSound])

  useEffect(() => {
    if (toggles > 0) controller.current?.togglePlay()
  }, [toggles])

  return (
    <aside className="player glass" aria-label={`Player: ${name}`}>
      <div className="player-frame" ref={box}>
        {failed && (
          <p role="alert">
            Spotify’s player did not load. <a href={`https://open.spotify.com/track/${id}`} target="_blank" rel="noreferrer">Listen on Spotify</a>
          </p>
        )}
      </div>
      <button type="button" className="round" aria-label="Close player" onClick={onClose}><Icon name="close" /></button>
    </aside>
  )
}
