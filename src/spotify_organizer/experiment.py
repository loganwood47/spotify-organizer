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
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class TrackSet:
    positives: list[str]
    candidates: list[str]


def select_tracks(
    conn: sqlite3.Connection, playlist: str, sample: int | None, days: int | None, seed: int
) -> TrackSet:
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
            "SELECT track_id FROM liked WHERE ? IS NULL OR added_at >= datetime('now', ?) ORDER BY track_id",
            (days, f"-{days} days"),
        )
        if r[0] not in excluded
    ]
    if sample is None or sample >= len(recent):
        return TrackSet(positives, recent)
    return TrackSet(positives, random.Random(seed).sample(recent, sample))


def load_embeddings(conn: sqlite3.Connection, track_ids: list[str], model: str) -> dict[str, np.ndarray]:
    placeholders = ",".join("?" * len(track_ids))
    rows = conn.execute(
        f"SELECT track_id, vector FROM embeddings WHERE model = ? AND track_id IN ({placeholders})",
        [model, *track_ids],
    )
    vectors = {r[0]: np.frombuffer(r[1], dtype=np.float32) for r in rows}
    return {t: v / np.linalg.norm(v) for t, v in vectors.items()}


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Probability that a random positive ranks above a random negative."""
    pos, neg = scores[labels], scores[~labels]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def cross_validate(
    signal_fn: Callable[[list[str], list[str]], dict[str, np.ndarray]],
    positives: list[str],
    negatives: list[str],
    folds: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Hide each fold of positives among the negatives; score how well each signal ranks them back.

    signal_fn(seeds, candidates) returns {signal name: scores}, higher is better.
    """
    positives = list(positives)
    random.Random(seed).shuffle(positives)
    results: dict[str, dict[str, list[float]]] = {}
    for f in range(folds):
        hidden = positives[f::folds]
        seeds = [t for t in positives if t not in set(hidden)]
        labels = np.array([True] * len(hidden) + [False] * len(negatives))
        k = len(hidden)
        for name, s in signal_fn(seeds, hidden + negatives).items():
            top = np.argsort(s)[::-1]
            m = results.setdefault(name, {"r_precision": [], "recall_at_50": [], "auc": []})
            m["r_precision"].append(labels[top[:k]].mean())
            m["recall_at_50"].append(labels[top[:50]].sum() / k)
            m["auc"].append(auc(s, labels))
    k = len(positives) / folds
    summary = {name: {metric: float(np.mean(v)) for metric, v in m.items()} for name, m in results.items()}
    summary["random"] = {
        "r_precision": k / (k + len(negatives)),
        "recall_at_50": 50 / (len(negatives) + k),
        "auc": 0.5,
    }
    return summary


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
