import { afterEach, expect, it, vi } from 'vitest'
import { coverUrl, findCover, mainColour } from './cover'

afterEach(() => vi.unstubAllGlobals())

it('accepts pictures only from Spotify image hosts', () => {
  const good = 'https://image-cdn-ak.spotifycdn.com/image/abc'
  expect(coverUrl({ thumbnail_url: good })).toBe(good)
  for (const bad of ['http://i.scdn.co/a', 'https://evil.com/a', 'https://notscdn.co/a', 'javascript:alert(1)', '', 7]) {
    expect(coverUrl({ thumbnail_url: bad })).toBeNull()
  }
  expect(coverUrl(null)).toBeNull()
})

it('looks a cover up once, and tries again after a dropped connection', async () => {
  const reply = { ok: true, json: async () => ({ thumbnail_url: 'https://i.scdn.co/image/x' }) }
  const fetch = vi.fn().mockRejectedValueOnce(new Error('offline')).mockResolvedValue(reply)
  vi.stubGlobal('fetch', fetch)
  expect(await findCover('a')).toBeNull()
  expect(await findCover('a')).toBe('https://i.scdn.co/image/x')
  await findCover('a')
  expect(fetch).toHaveBeenCalledTimes(2)
})

it('finds the vivid colour in a mostly grey cover, and none in a dull one', () => {
  const grey = [120, 120, 120, 255]
  const red = [220, 20, 30, 255]
  expect(mainColour([...grey, ...grey, ...grey, ...red])).toEqual([220, 20, 30])
  expect(mainColour([...grey, ...grey])).toBeNull()
  const beige = [185, 178, 166, 255] // measured from the Made in Lagos cover
  expect(mainColour([...beige, ...beige])).toBeNull()
})
