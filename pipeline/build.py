"""Write everything the website needs into web/public/catalog.

    python pipeline/build.py

Vectors are stored as one signed byte per number. That is a rounding error of at
most 0.012 standard deviations, and an eighth of the size of float64.
"""
import json

import numpy as np

from catalog import FEATURES, ROOT, build
from evaluate import evaluate
from model import scene_matrix, sound_matrix, unit

OUT = ROOT / "web" / "public" / "catalog"
FIXTURE = ROOT / "web" / "src" / "engine" / "parity.fixture.json"
SOUND_SCALE = 127 / 3


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def main():
    df, k1 = build()
    sound, mean, std = sound_matrix(df)
    scene, _, vocab, energy = scene_matrix(df, k1)

    sound_q = np.round(sound * SOUND_SCALE).astype(np.int8)
    peak = np.abs(scene).max(1, keepdims=True)
    scene_q = np.round(np.divide(scene, peak, out=np.zeros_like(scene), where=peak > 0) * 127).astype(np.int8)
    # Tracks by the same artist share a scene vector, so store each one once.
    _, first, index = np.unique(scene_q, axis=0, return_index=True, return_inverse=True)
    index = index.ravel()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sound.bin").write_bytes(sound_q.tobytes())
    (OUT / "scene.bin").write_bytes(scene_q[first].tobytes())
    write_json(OUT / "tracks.json", {
        "id": df.id.tolist(),
        "name": df.name.tolist(),
        "artist": [", ".join(a) for a in df.artists],
        "scene": index.tolist(),
        "team": np.flatnonzero(df.team).tolist(),
        "estimated": np.flatnonzero(df.imputed).tolist(),
    })
    write_json(OUT / "meta.json", {
        "count": len(df), "features": FEATURES, "mean": mean.tolist(), "std": std.tolist(),
        "soundScale": SOUND_SCALE, "sceneDims": scene.shape[1], "genreCount": len(vocab),
        "sceneEnergyKept": round(energy, 3),
        "evaluation": evaluate(df, k1),
    })

    # The website reimplements the scoring in TypeScript. These answers, worked
    # out here from the same bytes, are what its tests compare against.
    s, g = unit(sound_q.astype(float)), unit(scene_q.astype(float))
    cases = []
    for i in (0, 5, 1000, len(df) - 1):
        # A song with no scene vector is judged on sound alone.
        w = 0.5 if g[i].any() else 0.0
        score = (1 - w) * (s @ s[i]) + w * (g @ g[i])
        probe = np.linspace(0, len(df) - 1, 200).astype(int)
        cases.append({"seed": i, "probe": probe.tolist(), "score": score[probe].round(6).tolist()})
    write_json(FIXTURE, cases)
    print(f"{len(df):,} tracks, {len(first):,} scene vectors")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:12s} {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
