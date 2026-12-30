"""Two similarity signals, both cosine, blended.

Sound: eight audio features, standardised once.
Scene: which genres an artist's catalogue sits in, compressed with SVD so that
related genres (hip-hop and trap, say) end up close instead of orthogonal.
"""
from collections import Counter, defaultdict

import numpy as np

from catalog import FEATURES


def sound_matrix(df):
    x = df[FEATURES].to_numpy(float).copy()
    # Three features are squashed against zero; square root spreads them out.
    for f in ("acousticness", "instrumentalness", "speechiness"):
        j = FEATURES.index(f)
        x[:, j] = np.sqrt(x[:, j])
    # Tempo is heard in ratios: 60 to 120 is the same step as 120 to 240.
    t = FEATURES.index("tempo")
    x[:, t] = np.log2(np.clip(x[:, t], 40, 250))
    mean, std = x.mean(0), x.std(0)
    return np.clip((x - mean) / std, -3, 3), mean, std


def artist_genres(k1, solo_only=False):
    counts = defaultdict(Counter)
    for artists, genres in zip(k1.artists, k1.genres):
        if solo_only and len(artists) > 1:
            continue
        for a in artists:
            for g in genres:
                counts[a][g] += 1
    return counts


def scene_matrix(df, k1, k=32, solo_only=False):
    counts = artist_genres(k1, solo_only)
    vocab = sorted({g for c in counts.values() for g in c})
    col = {g: j for j, g in enumerate(vocab)}
    names = sorted(counts)
    m = np.zeros((len(names), len(vocab)))
    for i, a in enumerate(names):
        for g, n in counts[a].items():
            m[i, col[g]] = np.sqrt(n)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    # A = U S Vt, so A @ V lands in the same space for artists and for tracks.
    _, s, vt = np.linalg.svd(m, full_matrices=False)
    row = {a: i for i, a in enumerate(names)}
    own = np.zeros((len(df), len(vocab)))
    for i, artists in enumerate(df.artists):
        for a in artists:
            if a in row:
                own[i] += m[row[a]]
    latent = own @ vt[:k].T
    return unit(latent), own, vocab, float((s[:k] ** 2).sum() / (s ** 2).sum())


def unit(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)
