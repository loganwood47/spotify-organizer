"""Rank liked songs for a playlist, save suggestion rounds, and record reviews.

Signals for each candidate (higher is better, except harshness):
- effnet:  cosine similarity to the playlist centroid (Discogs-EffNet sound)
- clap:    cosine similarity to the playlist centroid (CLAP sound)
- vibe:    CLAP similarity to the playlist's vibe prompts minus the anti-vibe prompts
- harsh:   Essentia "aggressive" probability. It is penalized only above the
           playlist's own 90th percentile. High energy is fine. Harshness is not.

The weights are fixed by design, not fitted to the reviews: with ~20 reviews,
fitted weights would overfit.
"""

import json
import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from spotify_organizer.audio import EMBEDDING_MODEL
from spotify_organizer.clap import CLAP_MODEL, Clap
from spotify_organizer.experiment import load_embeddings

VIBES = {
    "Disco Vibes": (
        [
            "sunny daytime pool party house music with a funky bassline",
            "upbeat summer day club disco house with piano and groove",
            "bright funky nu-disco with swing and warm chords",
        ],
        [
            "dark heavy aggressive warehouse techno",
            "harsh distorted bass house with aggressive stabs",
            "sad melancholic downbeat electronic music",
        ],
    )
}
HARSH_PERCENTILE = 90
TOP, BOUNDARY = 15, 5
BOUNDARY_RANKS = (30, 80)  # Boundary picks come from this rank range, evenly spaced.
VERDICTS = ("add", "borderline", "fit_dislike", "no")

SCHEMA = """
CREATE TABLE IF NOT EXISTS suggestions (
    playlist   TEXT NOT NULL,
    round      INTEGER NOT NULL,
    position   INTEGER NOT NULL,
    track_id   TEXT NOT NULL REFERENCES tracks(id),
    kind       TEXT NOT NULL CHECK (kind IN ('top', 'boundary', 'version')),
    score      REAL,
    signals    TEXT,  -- JSON {signal: value}
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (playlist, round, position)
);
"""

# Suffixes that name another version of the same recording, not a new remix.
_VERSION_SUFFIX = re.compile(
    r"\s*(?:-|\(|\[)\s*(?:extended|original|radio|club|single|album)(?:\s+(?:mix|edit|version))?\s*[)\]]?\s*$",
    re.IGNORECASE,
)
_FEAT = re.compile(r"\s*[(\[](?:feat|ft|with)\.?\s[^)\]]*[)\]]", re.IGNORECASE)


def song_key(name: str, artists_json: str) -> tuple[str, str]:
    """(primary artist, title without feat. credits and version suffixes)."""
    title = _FEAT.sub("", name)
    while (stripped := _VERSION_SUFFIX.sub("", title)) != title:
        title = stripped
    return json.loads(artists_json)[0]["name"].casefold(), title.strip().casefold()


@dataclass
class Library:
    """Audio features of every track that has a complete analysis."""

    effnet: dict[str, np.ndarray]
    clap: dict[str, np.ndarray]
    harsh: dict[str, float]
    vibe: dict[str, float]

    @classmethod
    def load(cls, conn: sqlite3.Connection, track_ids: list[str], playlist: str, clap: Clap | None):
        effnet = load_embeddings(conn, track_ids, EMBEDDING_MODEL)
        clap_vectors = load_embeddings(conn, track_ids, CLAP_MODEL)
        placeholders = ",".join("?" * len(track_ids))
        harsh = {
            r[0]: json.loads(r[1])["aggressive"]
            for r in conn.execute(
                f"""
                SELECT track_id, moods FROM audio_analysis
                WHERE moods IS NOT NULL AND track_id IN ({placeholders})
                """,
                track_ids,
            )
        }
        ids = set(effnet) & set(clap_vectors) & set(harsh)
        vibe = {}
        if playlist in VIBES:
            clap = clap or Clap()
            pos, neg = (clap.text(p) for p in VIBES[playlist])
            for t in ids:
                vibe[t] = float((pos @ clap_vectors[t]).mean() - (neg @ clap_vectors[t]).mean())
        keep = lambda d: {t: d[t] for t in ids}  # noqa: E731
        return cls(keep(effnet), keep(clap_vectors), keep(harsh), vibe)

    def ids(self) -> set[str]:
        return set(self.effnet)


def _centroid_sim(vectors: dict[str, np.ndarray], seeds: list[str], cands: list[str]) -> np.ndarray:
    centroid = np.mean([vectors[t] for t in seeds], axis=0)
    return np.stack([vectors[t] for t in cands]) @ (centroid / np.linalg.norm(centroid))


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() or 1.0)


def signals(lib: Library, seeds: list[str], cands: list[str]) -> dict[str, np.ndarray]:
    """Raw signals plus the combined score for each candidate."""
    out = {
        "effnet": _centroid_sim(lib.effnet, seeds, cands),
        "clap": _centroid_sim(lib.clap, seeds, cands),
        "harsh": np.array([lib.harsh[t] for t in cands]),
    }
    seed_harsh = np.array([lib.harsh[t] for t in seeds])
    limit, spread = np.percentile(seed_harsh, HARSH_PERCENTILE), seed_harsh.std() or 1.0
    penalty = np.maximum(0.0, out["harsh"] - limit) / spread
    combined = _z(out["effnet"]) + _z(out["clap"]) - penalty
    if lib.vibe:
        out["vibe"] = np.array([lib.vibe[t] for t in cands])
        combined = combined + _z(out["vibe"])
    out["combined"] = combined
    return out


def reviewed(conn: sqlite3.Connection, playlist: str) -> dict[str, str]:
    return dict(
        conn.execute("SELECT track_id, verdict FROM reviews WHERE playlist = ?", (playlist,)).fetchall()
    )


def build_round(
    conn: sqlite3.Connection, lib: Library, playlist: str, positives: list[str], candidates: list[str]
) -> list[dict]:
    """Pick top and boundary suggestions, plus other versions of playlist songs."""
    seeds = [t for t in positives if t in lib.ids()]
    done = reviewed(conn, playlist)
    every = positives + candidates
    rows = {
        r["id"]: r
        for r in conn.execute(
            f"SELECT id, name, artists, isrc FROM tracks WHERE id IN ({','.join('?' * len(every))})", every
        )
    }
    playlist_isrcs = {rows[t]["isrc"] for t in positives if rows[t]["isrc"]}
    playlist_songs = {song_key(rows[t]["name"], rows[t]["artists"]) for t in positives}

    pool, versions = [], []
    for t in candidates:
        if t not in lib.ids() or t in done or rows[t]["isrc"] in playlist_isrcs:
            continue  # Same recording as a playlist track, or already reviewed.
        (versions if song_key(rows[t]["name"], rows[t]["artists"]) in playlist_songs else pool).append(t)

    sig = signals(lib, seeds, pool + versions)
    order = np.argsort(-sig["combined"][: len(pool)])
    lo, hi = BOUNDARY_RANKS
    boundary_ranks = np.linspace(lo, min(hi, len(pool) - 1), BOUNDARY).round().astype(int)
    picks = [(i, "top") for i in order[:TOP]] + [(order[r], "boundary") for r in boundary_ranks]
    picks += [(len(pool) + i, "version") for i in range(len(versions))]

    ranked = pool + versions
    rank_of = {int(i): r for r, i in enumerate(order)}
    return [
        {
            "track_id": ranked[i],
            "kind": kind,
            "rank": rank_of.get(int(i)),
            "score": float(sig["combined"][i]),
            "signals": {name: round(float(v[i]), 4) for name, v in sig.items() if name != "combined"},
        }
        for i, kind in picks
    ]


def save_round(conn: sqlite3.Connection, playlist: str, picks: list[dict]) -> int:
    conn.executescript(SCHEMA)
    last = conn.execute("SELECT MAX(round) FROM suggestions WHERE playlist = ?", (playlist,)).fetchone()[0]
    number = (last or 1) + 1  # Round 1 was reviewed before rounds were saved.
    with conn:
        conn.executemany(
            """
            INSERT INTO suggestions (playlist, round, position, track_id, kind, score, signals)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (playlist, number, pos, p["track_id"], p["kind"], p["score"], json.dumps(p["signals"]))
                for pos, p in enumerate(picks, start=1)
            ],
        )
    return number


def record_reviews(conn: sqlite3.Connection, playlist: str, entries: list[str]) -> int:
    """Record reviews for the latest round. Each entry is POSITION=VERDICT[:note]."""
    conn.executescript(SCHEMA)
    number = conn.execute("SELECT MAX(round) FROM suggestions WHERE playlist = ?", (playlist,)).fetchone()[0]
    if number is None:
        raise SystemExit(f"No saved suggestion round for {playlist!r}.")
    positions = dict(
        conn.execute(
            "SELECT position, track_id FROM suggestions WHERE playlist = ? AND round = ?", (playlist, number)
        ).fetchall()
    )
    parsed = []
    for entry in entries:
        position, _, rest = entry.partition("=")
        verdict, _, note = rest.partition(":")
        if not position.isdigit() or int(position) not in positions or verdict not in VERDICTS:
            raise SystemExit(f"Bad review {entry!r}. Use POSITION=VERDICT[:note], verdict in {VERDICTS}.")
        parsed.append((positions[int(position)], playlist, verdict, note.strip() or None))
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO reviews (track_id, playlist, verdict, note) VALUES (?, ?, ?, ?)", parsed
        )
    return number
