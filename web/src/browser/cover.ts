/**
 * Album covers come from Spotify's public oEmbed endpoint, which needs no key.
 * The browser asks for them directly, so there is still no server.
 */
const found = new Map<string, Promise<string | null>>()

export function coverUrl(reply: unknown): string | null {
  const url = (reply as { thumbnail_url?: unknown } | null)?.thumbnail_url
  if (typeof url !== 'string' || !URL.canParse(url)) return null
  const { protocol, hostname } = new URL(url)
  // Only ever load pictures from Spotify's own image hosts.
  const trusted = /(^|\.)(spotifycdn\.com|scdn\.co)$/.test(hostname)
  return protocol === 'https:' && trusted ? url : null
}

export function findCover(id: string): Promise<string | null> {
  const known = found.get(id)
  if (known) return known
  const request = fetch(`https://open.spotify.com/oembed?url=https://open.spotify.com/track/${id}`)
    .then(async (r) => (r.ok ? coverUrl(await r.json()) : null))
    .catch(() => {
      found.delete(id) // A dropped connection is worth another try later.
      return null
    })
  found.set(id, request)
  return request
}

export type Rgb = [number, number, number]

const DULL = 36

/** The most colourful part of a picture, or null if it is all dull. */
export function mainColour(pixels: ArrayLike<number>): Rgb | null {
  const sum = [0, 0, 0]
  let weight = 0
  for (let i = 0; i < pixels.length; i += 4) {
    const [r, g, b] = [pixels[i], pixels[i + 1], pixels[i + 2]]
    const spread = (Math.max(r, g, b) - Math.min(r, g, b)) / 255
    // Squaring lets a small vivid area outvote a large dull one.
    const w = spread * spread
    sum[0] += r * w
    sum[1] += g * w
    sum[2] += b * w
    weight += w
  }
  if (weight === 0) return null
  const colour = sum.map((v) => Math.round(v / weight)) as Rgb
  // Beige and near-grey covers make a muddy tint. The page's own violet is better.
  return Math.max(...colour) - Math.min(...colour) < DULL ? null : colour
}

export async function coverColour(id: string): Promise<Rgb | null> {
  const url = await findCover(id)
  if (!url) return null
  try {
    const image = new Image()
    image.crossOrigin = 'anonymous'
    image.src = url
    await image.decode()
    const size = 24
    const canvas = Object.assign(document.createElement('canvas'), { width: size, height: size })
    const pen = canvas.getContext('2d', { willReadFrequently: true })
    if (!pen) return null
    pen.drawImage(image, 0, 0, size, size)
    return mainColour(pen.getImageData(0, 0, size, size).data)
  } catch {
    return null
  }
}
