"""Turn the raw 2024 CSVs into one clean table of tracks.

Why start from the raw files: cleaned_combined_data.csv holds z-scores for only
four features. The Kaggle files still have loudness, acousticness,
instrumentalness, speechiness and genre, which are what separate a quiet piano
ballad from a quiet rap track.
"""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "dataCollectionFiles"

FEATURES = ["danceability", "energy", "valence", "tempo",
            "loudness", "acousticness", "instrumentalness", "speechiness"]
CORE = FEATURES[:4]  # all the team's hand-collected songs have
MIN_POPULARITY = 45

NOISE = re.compile(
    r"white noise|brown noise|pink noise|rain sounds|sound effect|hair dryer|"
    r"silent track|pause track|meeresrauschen|loopable|sleep sounds|asmr", re.I)


def split_artists(value, style):
    if not isinstance(value, str):
        return []
    if style == "list":
        try:
            return [str(a).strip() for a in ast.literal_eval(value)]
        except (ValueError, SyntaxError):
            return [value.strip()]
    sep = ";" if style == "semicolon" else ","
    return [a.strip() for a in value.split(sep) if a.strip()]


def song_key(name, artists):
    """The same recording appears under many ids; this groups them."""
    base = re.sub(r"\s*[\(\[](feat|with|ft)\b.*?[\)\]]", "", name, flags=re.I)
    base = re.sub(r"\s+-\s+.*(remaster|single version|radio edit|mono|stereo).*$", "", base, flags=re.I)
    return re.sub(r"\W+", "", base.lower()), artists[0].lower()


def load():
    k1 = pd.read_csv(RAW / "kaggle_data.csv")
    genres = k1.groupby("track_id").track_genre.agg(lambda g: sorted(set(g)))
    k1 = k1.drop_duplicates("track_id").rename(columns={"track_id": "id", "track_name": "name"})
    k1["artists"] = [split_artists(a, "semicolon") for a in k1.artists]
    k1["genres"] = k1.id.map(genres)
    k2 = pd.read_csv(RAW / "kaggle_2_data.csv")
    k2["artists"] = [split_artists(a, "list") for a in k2.artists]
    k2["genres"] = [[] for _ in range(len(k2))]
    team = pd.read_csv(RAW / "spotify_data.csv").rename(columns={"artist": "artists"})
    team["artists"] = [split_artists(a, "comma") for a in team.artists]
    team["genres"] = [[] for _ in range(len(team))]
    return k1, k2, team


def build(min_popularity=MIN_POPULARITY):
    k1, k2, team = load()
    team_ids = set(team.id)
    cols = ["id", "name", "artists", "popularity", "genres"] + FEATURES
    df = pd.concat([k1[cols], k2[cols]], ignore_index=True)
    # k1 comes first, so an id in both files keeps its genre labels.
    df = df.drop_duplicates("id")
    df = df[df.name.notna() & (df.artists.str.len() > 0)]
    df["team"] = df.id.isin(team_ids)

    # A track with no genre signal at all cannot be placed in a scene.
    labelled = {a for artists in k1.artists for a in artists}
    placed = pd.Series([any(a in labelled for a in artists) for artists in df.artists], index=df.index)

    text = df.name + " " + df.artists.str.join(" ")
    real_music = (df.tempo > 0) & (df.danceability > 0) & (df.speechiness < 0.8) & ~text.str.contains(NOISE)
    df = df[df.team | (real_music & placed & (df.popularity >= min_popularity))]

    # Team songs Kaggle never had: only four features are known for them.
    missing = team[~team.id.isin(df.id)].copy()
    missing["team"], missing["popularity"] = True, 100
    df = pd.concat([df, missing[[c for c in cols + ["team"] if c in missing]]], ignore_index=True)

    df["key"] = [song_key(n, a) for n, a in zip(df.name, df.artists)]
    df = df.sort_values(["team", "popularity"], ascending=False, kind="stable")
    df = df.drop_duplicates("key").reset_index(drop=True)
    return impute(df), k1


def impute(df, k=25):
    """Fill the unknown features from the k tracks closest on the known four."""
    known = df[FEATURES].notna().all(axis=1).to_numpy()
    core = df[CORE].to_numpy(float)
    z = (core - core.mean(0)) / core.std(0)
    ref = np.flatnonzero(known)
    df["imputed"] = ~known
    for i in np.flatnonzero(~known):
        near = ref[np.argsort(((z[ref] - z[i]) ** 2).sum(1))[:k]]
        for f in FEATURES[4:]:
            df.loc[i, f] = df.loc[near, f].median()
    return df
