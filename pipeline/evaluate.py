"""Score the 2024 recommender and the new one on the same songs.

There is no listening history in this project, so nobody can say which
recommendation a person would have liked. Two stand-ins are used instead:

  genre@10         of the top 10, how many share a genre label with the seed?
                   Only fair for models that never see genre.
  collaborator@10  of the top 10, how many are by someone who has recorded with
                   the seed's artist? Genre profiles for this test come from solo
                   tracks only, so a shared track cannot give the answer away.

Songs by the seed's own artist never count in either test.
"""
from collections import defaultdict

import numpy as np
import pandas as pd

from catalog import CORE, ROOT, build
from model import scene_matrix, sound_matrix, unit

SCENE_WEIGHT = 0.5


def cos(a, b):
    return unit(a) @ unit(b).T


def legacy_scores(x, q):
    """combined.py as it was run in 2024, on any table of the four features.

    The catalogue is projected from min-max scaled values, but the query song is
    projected from standardised ones, so the two sit in different spaces.
    """
    z = (x - x.mean(0)) / x.std(0)
    m = (x - x.min(0)) / (x.max(0) - x.min(0))
    _, _, vt = np.linalg.svd(m, full_matrices=False)
    v = vt[:2].T
    return 0.6 * cos(z[q] @ v, m @ v) + 0.4 * cos(z[q], z)


def genre_at_10(df, scores, q, labels, first):
    hits, labelled = [], labels.any(1)
    for r, i in enumerate(q):
        s = np.where(labelled & (first != first[i]), scores[r], -np.inf)
        top = np.argpartition(-s, 10)[:10]
        hits.append((labels[top] & labels[i]).any(1).mean())
    return float(np.mean(hits))


def collaborator_at_10(df, scores, q, collab):
    hits = []
    for r, i in enumerate(q):
        own = set(df.artists[i])
        partners = set().union(*(collab[a] for a in own)) - own
        order = np.argsort(-scores[r])[:400]
        top = [j for j in order if not own & set(df.artists[j])][:10]
        hits.append(np.mean([bool(partners & set(df.artists[j])) for j in top]))
    return float(np.mean(hits))


def legacy_showcase(track_id="4RVwu0g32PAqgUiJoXsdF8", n=5):
    """What the 2024 code returned on the 2024 dataset."""
    raw = pd.read_csv(ROOT / "dataCollectionFiles" / "combined_music_data.csv")
    i = int(np.flatnonzero(raw.id == track_id)[0])
    s = legacy_scores(raw[CORE].to_numpy(float), [i])[0]
    top = [j for j in np.argsort(-s) if j != i][:n]
    clean = raw.artist.str.replace(r"[\[\]']", "", regex=True).str.replace(";", ", ")
    return [{"name": raw.name[j], "artist": clean[j], "tempo": float(raw.tempo[j])} for j in top]


def evaluate(df, k1, n=1000, seed=7):
    rng = np.random.default_rng(seed)
    sound, *_ = sound_matrix(df)
    scene, _, vocab, _ = scene_matrix(df, k1, solo_only=True)
    core = df[CORE].to_numpy(float)
    col = {g: j for j, g in enumerate(vocab)}
    labels = np.zeros((len(df), len(vocab)), bool)
    for i, gs in enumerate(df.genres):
        for g in gs:
            if g in col:
                labels[i, col[g]] = True
    first = np.array([a[0] for a in df.artists])

    q = rng.choice(np.flatnonzero(labels.any(1)), n, replace=False)
    pool = labels[labels.any(1)]
    genre = {
        "random": float(np.mean([(pool & labels[i]).any(1).mean() for i in q])),
        "legacy": genre_at_10(df, legacy_scores(core, q), q, labels, first),
        "sound": genre_at_10(df, cos(sound[q], sound), q, labels, first),
    }

    collab = defaultdict(set)
    for artists in list(k1.artists) + list(df.artists):
        for a in artists:
            collab[a] |= set(artists) - {a}
    eligible = np.array([any(collab[a] for a in artists) for artists in df.artists])
    q = rng.choice(np.flatnonzero(eligible & (np.abs(scene).sum(1) > 0)), n, replace=False)
    s = cos(sound[q], sound)
    g = scene[q] @ scene.T
    collaborator = {
        "random": collaborator_at_10(df, rng.random((n, len(df))), q, collab),
        "legacy": collaborator_at_10(df, legacy_scores(core, q), q, collab),
        "sound": collaborator_at_10(df, s, q, collab),
        "blend": collaborator_at_10(df, (1 - SCENE_WEIGHT) * s + SCENE_WEIGHT * g, q, collab),
    }
    return {"queries": n, "genreAt10": genre, "collaboratorAt10": collaborator,
            "legacyShowcase": legacy_showcase()}


if __name__ == "__main__":
    import json
    print(json.dumps(evaluate(*build()), indent=2, ensure_ascii=False))
