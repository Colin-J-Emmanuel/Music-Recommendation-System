/** The parts of Spotify's iFrame API that the player uses. */
export interface Controller {
  loadUri(uri: string): void
  play(): void
  togglePlay(): void
  destroy(): void
  addListener(event: 'ready', run: () => void): void
  addListener(event: 'playback_update', run: (e: { data: { isPaused: boolean } }) => void): void
}

interface Api {
  createController(
    element: HTMLElement,
    options: { uri: string; width: string; height: number },
    ready: (controller: Controller) => void,
  ): void
}

declare global {
  interface Window {
    onSpotifyIframeApiReady?: (api: Api) => void
  }
}

let api: Promise<Api> | null = null

/** Loaded on the first play, so visitors who never press play never fetch it. */
export function spotifyApi(): Promise<Api> {
  api ??= new Promise<Api>((resolve, reject) => {
    window.onSpotifyIframeApiReady = resolve
    const script = document.createElement('script')
    script.src = 'https://open.spotify.com/embed/iframe-api/v1'
    script.async = true
    script.onerror = () => {
      script.remove()
      api = null // Let the next press try again.
      reject(new Error('Spotify player did not load'))
    }
    document.head.append(script)
  })
  return api
}
