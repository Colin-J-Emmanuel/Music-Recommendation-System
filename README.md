# Cosine

**Live: [cosine-music-one.vercel.app](https://cosine-music-one.vercel.app)**

Pick songs you love and get twenty more that sound like them. It runs entirely in the browser: no login, no API key, no server of ours. Album covers and playback come straight from Spotify's public embeds.

This started as a linear algebra project at Columbia in 2024, by Colin J. Emmanuel, Jaden Hinton and Anya Jajodia. The original scripts are still in the root of this repo. The 2026 rebuild is in `pipeline/` and `web/`.

## The first version recommended silence

Give the 2024 recommender Billie Eilish's "Happier Than Ever" and it returned "Pause Track", "Pure White Noise" and three more tracks with a tempo of 0.

`combined.py` projected the catalog from **min-max scaled** features but projected the query song from **standardised** ones. Cosine similarity compares directions from the origin, and the two scalings put the origin in different places, so the comparison meant very little. The clue was already in `spotify_stats_new.csv`, where the averages for some recommendations sit exactly on the dataset minimum.

Other things fixed along the way:

- `svd.py` multiplied by Σ twice. If `A = UΣVᵀ`, then `AV` is already `UΣ`.
- Only four features were used, and SVD then reduced those to two.
- The catalog held silent tracks, sound effects, audiobooks and many copies of the same song.
- The old README described collaborative filtering. There is no user listening data in this project, so it has only ever been content-based.
- `p_value.py` reports root mean squared error under the name MSE.

## How it works

```
raw CSVs ──▶ catalog.py ──▶ model.py ──▶ build.py ──▶ web/public/catalog ──▶ browser
             clean, dedupe   two matrices  1 byte/number   4.5 MB of files     ranks 52,818 songs
```

**Sound.** Eight audio features, standardised once. Tempo is put on a log scale because it is heard in ratios. Three features that bunch up near zero get a square root.

**Scene.** An artist × genre matrix (114 genres), reduced to 32 dimensions with SVD. Related genres end up near each other instead of being unrelated columns.

**Score.** `0.5 · cos(sound) + 0.5 · cos(scene)`, shown as the angle whose cosine is that score. The slider changes the weights.

**Several songs.** Each one gets its own ranking and they take turns picking. Averaging them would describe music nobody asked for.

## Is it better?

There is no listening history to test against, so `pipeline/evaluate.py` uses two stand-ins. Each covers 1,000 songs from the new catalog, and songs by the same artist never count.

| Top 10 picks that… | Random | 2024 | Sound only | Sound + scene |
|---|---|---|---|---|
| share a genre label | 2.3% | 6.5% | 13.2% | n/a |
| are by a past collaborator of the artist | 0.9% | 1.3% | 3.7% | **9.9%** |

The genre test is left blank for the combined model because that model is given genre, so the result would be circular. For the collaborator test, genre profiles are built from solo tracks only, so a shared track cannot give the answer away.

These measure whether picks are plausible. They do not measure whether a person would enjoy them.

## Decisions

| Decision | Why | What it costs |
|---|---|---|
| No Spotify Web API | Spotify closed audio features and recommendations to new apps in November 2024, and since 2026 development apps are limited to five users | The catalog is frozen; most songs are from before 2023 |
| Rank in the browser | No cold starts, no hosting bill, nothing to keep running | A one-time download of about 2.7 MB compressed |
| Spotify's embedded player and oEmbed covers | Both work from a track id alone, with no key | Styling is Spotify's. If covers fail to load, each song shows its wave instead |
| Spotify's iFrame API, loaded on the first play | One press plays the song, and the button shows whether sound is really playing | Some browsers block autoplay, so there you press Spotify's button too |
| SVD to 32 dimensions, not all 114 | Smaller download | In tuning runs, about 1.6 points of collaborator score |
| Songs need popularity 45+ and an artist with genre data | Removes obscure duplicates and noise | Some real songs are missing |
| Scoring written twice, in Python and TypeScript | The tests check one against the other | Two places to change |

20 of the team's hand-picked songs were never in the Kaggle data, so only four of their eight features are known. The rest are estimated from the 25 most similar tracks.

## Visual design

**Two colours carry the idea.** Pink is your song, blue is the match. Each song is drawn as a wave from its own data: tempo sets how many crests, energy how tall, danceability how strongly it pulses. Where the songs agree, the colours combine. The light theme multiplies them like inks in a two-colour print. The dark theme adds them like stage lights.

**The page takes its tint from the cover.** The browser reads the most vivid colour in your song's cover and keeps its hue, but sets the lightness itself so that text stays readable on any cover. Spotify's [design rules](https://developer.spotify.com/documentation/design) allow taking a colour from artwork but not cropping, blurring or covering it, so covers are always shown whole with the buttons beside them.

**Two materials**, the rule carried over from [Five Lights](https://github.com/Colin-J-Emmanuel/fivelights). Clear glass is only for controls that float: the top bar and the player. Anything people read or fill in sits on a more solid surface. *Reduce transparency* and *Reduce motion* are both respected.

Earlier versions are kept in [`docs/design/`](docs/design/).

## Run it

```bash
cd web
npm install
npm run dev     # http://localhost:5173
npm test
```

The catalog files are committed, so Python is only needed to rebuild them:

```bash
pip install -r pipeline/requirements.txt
python pipeline/build.py      # about a minute
python pipeline/evaluate.py   # prints the scores
```

## Deploy to Vercel

Import the repo and set **Root Directory** to `web`. Vercel detects Vite. There are no environment variables.

## Layout

```
pipeline/   catalog.py  model.py  evaluate.py  build.py
web/src/    engine/ (load, score, search)  browser/ (covers, theme)  components/  App.tsx
docs/design/   renders of each version and why it changed
*.py, auth.js, dataCollectionFiles/   the 2024 project
```

## Credits

The 2024 project: [Colin J. Emmanuel](https://github.com/Colin-J-Emmanuel), [Jaden Hinton](https://github.com/Just-Jaden) and [Anya Jajodia](https://github.com/AnyaJajodia). Not affiliated with Spotify.
