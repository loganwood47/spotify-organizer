"""Find groups of recent likes that sound alike, to propose new playlists.

All likes from the last `days` days are clustered, also the ones already in playlists: a song can
belong to a playlist and to a new group. Spherical k-means on EffNet vectors centered on the library
mean (the same space rank.py uses). The best of several seeds (highest mean similarity to the
cluster center) is kept, so a run is reproducible.

Each cluster is compared with the centroid of every owned playlist. A cluster with a low best
similarity is a candidate for a new playlist. A cluster close to a small playlist may instead
show that the playlist is missing songs.
"""

import sqlite3
from collections import Counter
from dataclasses import dataclass

import numpy as np

from spotify_organizer import rank

K, SEEDS, ITERATIONS, MIN_SIZE, MIN_PLAYLIST = 12, 8, 50, 15, 6

SCHEMA = """
CREATE TABLE IF NOT EXISTS clusters (
    cluster    INTEGER NOT NULL,
    track_id   TEXT NOT NULL REFERENCES tracks(id),
    similarity REAL NOT NULL,  -- cosine similarity to the cluster center
    PRIMARY KEY (cluster, track_id)
);
"""


@dataclass
class Cluster:
    number: int
    tracks: list[str]  # closest to the center first
    closest: list[tuple[str, float]]  # (owned playlist, similarity), best first
    in_playlists: list[tuple[str, int]]  # owned playlists that hold the most members


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def kmeans(x: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means on unit rows. Return (labels, unit centers)."""
    centers = x[np.random.default_rng(seed).choice(len(x), k, replace=False)]
    for _ in range(ITERATIONS):
        labels = np.argmax(x @ centers.T, axis=1)
        centers = _unit(
            np.stack([x[labels == j].mean(axis=0) if (labels == j).any() else centers[j] for j in range(k)])
        )
    return labels, centers


def owned_playlists(conn: sqlite3.Connection) -> dict[str, list[str]]:
    rows = conn.execute(
        """
        WITH me AS (SELECT owner_id FROM playlists WHERE name = 'Disco Vibes')
        SELECT p.name, pi.track_id FROM playlists p JOIN playlist_items pi ON pi.playlist_id = p.id
        WHERE p.owner_id = (SELECT owner_id FROM me) AND p.name != ''
        """
    )
    out: dict[str, list[str]] = {}
    for name, track_id in rows:
        out.setdefault(name, []).append(track_id)
    return out


def run(conn: sqlite3.Connection, days: int) -> list[Cluster]:
    """Cluster recent likes, save the clusters, and return them (largest overlap info included)."""
    recent = [
        r[0]
        for r in conn.execute(
            "SELECT track_id FROM liked WHERE added_at >= datetime('now', ?) ORDER BY rowid",
            (f"-{days} days",),
        )
    ]
    owned = owned_playlists(conn)
    every = {r[0] for r in conn.execute("SELECT track_id FROM liked")} | {
        t for v in owned.values() for t in v
    }
    lib = rank.Library.load(conn, list(every))
    ids = [t for t in recent if t in lib.ids()]
    x = _unit(np.stack([lib.effnet[t] for t in ids]) - lib.center)
    labels, centers = max(
        (kmeans(x, K, s) for s in range(SEEDS)), key=lambda r: np.mean(np.sum(x * r[1][r[0]], axis=1))
    )

    centroids = {
        p: _unit(np.mean([lib.effnet[t] for t in v if t in lib.ids()], axis=0) - lib.center)
        for p, v in owned.items()
        if sum(t in lib.ids() for t in v) >= MIN_PLAYLIST
    }
    member_of: dict[str, set[str]] = {}
    for p, v in owned.items():
        for t in v:
            member_of.setdefault(t, set()).add(p)

    clusters, rows = [], []
    for j in range(K):
        idx = np.where(labels == j)[0]
        if len(idx) < MIN_SIZE:
            continue
        sim = x[idx] @ centers[j]
        order = idx[np.argsort(-sim)]
        tracks = [ids[i] for i in order]
        rows += [(j, ids[i], float(x[i] @ centers[j])) for i in order]
        closest = sorted(((p, float(centers[j] @ c)) for p, c in centroids.items()), key=lambda r: -r[1])
        overlap = Counter(p for t in tracks for p in member_of.get(t, ()))
        clusters.append(Cluster(j, tracks, closest[:2], overlap.most_common(3)))

    conn.executescript(SCHEMA)
    with conn:
        conn.execute("DELETE FROM clusters")
        conn.executemany("INSERT INTO clusters VALUES (?, ?, ?)", rows)
    return sorted(clusters, key=lambda c: c.closest[0][1])


def cluster_tracks(conn: sqlite3.Connection, number: int) -> list[str]:
    """Tracks of a saved cluster, closest to the center first."""
    conn.executescript(SCHEMA)
    tracks = [
        r[0]
        for r in conn.execute(
            "SELECT track_id FROM clusters WHERE cluster = ? ORDER BY similarity DESC", (number,)
        )
    ]
    if not tracks:
        raise SystemExit(f"No saved cluster {number}. Run: spotify-organizer discover")
    return tracks
