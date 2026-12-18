"""One-playlist experiment: can audio embeddings find tracks that belong in a playlist?

Positives are the playlist's tracks. Candidates are a seeded random sample of
recent likes that are not in the playlist. With k-fold cross-validation, we hide
one fold of positives among the candidates, rank all of them by similarity to
the remaining positives, and measure how many hidden positives rank at the top.

The candidates are not true negatives: some of them can fit the playlist.
High-ranked candidates are suggestions to review, not only errors.
"""

import json
import random
import sqlite3
from dataclasses import dataclass

import numpy as np

KNN = 5


@dataclass
class TrackSet:
    positives: list[str]
    candidates: list[str]


def select_tracks(conn: sqlite3.Connection, playlist: str, sample: int, days: int, seed: int) -> TrackSet:
    positives = [
        r[0]
        for r in conn.execute(
            """
            SELECT DISTINCT pi.track_id FROM playlist_items pi
            JOIN playlists p ON p.id = pi.playlist_id WHERE p.name = ?
            ORDER BY pi.track_id
            """,
            (playlist,),
        )
    ]
    if not positives:
        raise SystemExit(f"No tracks found for playlist {playlist!r}. Run sync, and check the name.")
    excluded = set(positives)
    recent = [
        r[0]
        for r in conn.execute(
            "SELECT track_id FROM liked WHERE added_at >= datetime('now', ?) ORDER BY track_id",
            (f"-{days} days",),
        )
        if r[0] not in excluded
    ]
    return TrackSet(positives, random.Random(seed).sample(recent, min(sample, len(recent))))


def load_embeddings(conn: sqlite3.Connection, track_ids: list[str], model: str) -> dict[str, np.ndarray]:
    placeholders = ",".join("?" * len(track_ids))
    rows = conn.execute(
        f"SELECT track_id, vector FROM embeddings WHERE model = ? AND track_id IN ({placeholders})",
        [model, *track_ids],
    )
    vectors = {r[0]: np.frombuffer(r[1], dtype=np.float32) for r in rows}
    return {t: v / np.linalg.norm(v) for t, v in vectors.items()}


def score(seeds: np.ndarray, candidates: np.ndarray, method: str) -> np.ndarray:
    """Cosine similarity of each candidate to the seed tracks. Inputs are L2-normalized rows."""
    if method == "centroid":
        centroid = seeds.mean(axis=0)
        return candidates @ (centroid / np.linalg.norm(centroid))
    sims = candidates @ seeds.T
    return np.sort(sims, axis=1)[:, -KNN:].mean(axis=1)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Probability that a random positive ranks above a random negative."""
    pos, neg = scores[labels], scores[~labels]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def cross_validate(
    vectors: dict[str, np.ndarray], tracks: TrackSet, folds: int, seed: int
) -> dict[str, dict[str, float]]:
    positives = [t for t in tracks.positives if t in vectors]
    negatives = [t for t in tracks.candidates if t in vectors]
    random.Random(seed).shuffle(positives)
    neg_matrix = np.stack([vectors[t] for t in negatives])
    results: dict[str, dict[str, list[float]]] = {}
    for f in range(folds):
        hidden = positives[f::folds]
        seeds = np.stack([vectors[t] for t in positives if t not in set(hidden)])
        candidates = np.vstack([np.stack([vectors[t] for t in hidden]), neg_matrix])
        labels = np.array([True] * len(hidden) + [False] * len(negatives))
        k = len(hidden)
        for method in ("centroid", "knn"):
            s = score(seeds, candidates, method)
            top = np.argsort(s)[::-1]
            m = results.setdefault(method, {"r_precision": [], "recall_at_50": [], "auc": []})
            m["r_precision"].append(labels[top[:k]].mean())
            m["recall_at_50"].append(labels[top[:50]].sum() / k)
            m["auc"].append(auc(s, labels))
    baseline = len(positives) / folds / (len(positives) / folds + len(negatives))
    summary = {method: {name: float(np.mean(v)) for name, v in m.items()} for method, m in results.items()}
    summary["random"] = {"r_precision": baseline, "recall_at_50": 50 / (len(negatives) + k), "auc": 0.5}
    return summary


def suggestions(conn: sqlite3.Connection, vectors: dict[str, np.ndarray], tracks: TrackSet, n: int) -> list:
    """Rank candidates by kNN similarity to all positives."""
    positives = np.stack([vectors[t] for t in tracks.positives if t in vectors])
    candidates = [t for t in tracks.candidates if t in vectors]
    s = score(positives, np.stack([vectors[t] for t in candidates]), "knn")
    ranked = sorted(zip(candidates, s, strict=True), key=lambda x: -x[1])[:n]
    rows = []
    for track_id, sim in ranked:
        r = conn.execute(
            """
            SELECT t.name, t.artists, a.bpm, a.key, a.scale, a.styles
            FROM tracks t JOIN audio_analysis a ON a.track_id = t.id WHERE t.id = ?
            """,
            (track_id,),
        ).fetchone()
        rows.append((float(sim), r))
    return rows


def style_profile(conn: sqlite3.Connection, track_ids: list[str], n: int = 10) -> list[tuple[str, int]]:
    """Most frequent top-1 Discogs style across the tracks."""
    counts: dict[str, int] = {}
    rows = conn.execute(
        f"SELECT styles FROM audio_analysis WHERE track_id IN ({','.join('?' * len(track_ids))})",
        track_ids,
    )
    for (styles,) in rows:
        top = json.loads(styles)[0][0]
        counts[top] = counts.get(top, 0) + 1
    return sorted(counts.items(), key=lambda x: -x[1])[:n]
