"""Rank liked songs for a playlist, save suggestion rounds, and record reviews.

Signals for each candidate:
- effnet:  cosine similarity to the playlist centroid, after subtracting the library mean from all
           vectors (Discogs-EffNet sound). Without centering, every playlist in a house-heavy library
           points at "house", and all playlists get the same suggestions. Centering raised holdout AUC
           on Disco Vibes 0.82->0.87, Sunny Day Vibes 0.69->0.77, Latin House 0.83->0.87.
- harsh:   Essentia "aggressive" probability. Penalized only above the playlist's 90th percentile.
           High energy is fine (Favour scores 0.12). Harshness is not.
- bpm:     penalized outside the playlist's 10th-90th percentile range (plus a small margin).
           Detections with low confidence are not penalized, because they are often wrong.
- recency: 2^(-years since the like / 3). Taste changes: in round 4, "right vibe, but I don't like
           it" picks were liked 3.6 years ago on average, "add" picks 2.1 years ago.
           Throwback picks (likes older than 3 years, ranked without recency) keep old songs that
           still work in each round.

A "party" mood term (theme:party/happy/upbeat) helped Disco Vibes before centering. After
centering it lowered holdout AUC on all three playlists, so it is not used.
Review rounds 1-2 chose these signals. CLAP text "vibe" prompts ranked sunny but slow tracks
too high (AUC 0.37 on 38 reviews), so CLAP is not used. The weights are fixed, not fitted:
with ~40 reviews, fitted weights would overfit.
"""

import json
import re
import sqlite3
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from spotify_organizer.audio import EMBEDDING_MODEL
from spotify_organizer.experiment import load_embeddings

HARSH_PERCENTILE = 90
BPM_PERCENTILES, BPM_MARGIN, BPM_SCALE = (10, 90), 2.0, 4.0  # BPM_SCALE: BPM off-range per penalty unit
MIN_BPM_CONFIDENCE = 2.0  # RhythmExtractor2013 confidence (0-5.3). Below this, BPM is unreliable.
RECENCY_HALF_LIFE, RECENCY_WEIGHT = 3.0, 1.0  # years; weight in z-score units (1.0: best would-add AUC)
TOP, BOUNDARY, THROWBACK = 15, 5, 2
BOUNDARY_RANKS = (30, 80)  # Boundary picks come from this rank range, evenly spaced.
VERDICTS = ("add", "borderline", "fit_dislike", "no")

SCHEMA = """
CREATE TABLE IF NOT EXISTS suggestions (
    playlist   TEXT NOT NULL,
    round      INTEGER NOT NULL,
    position   INTEGER NOT NULL,
    track_id   TEXT NOT NULL REFERENCES tracks(id),
    kind       TEXT NOT NULL CHECK (kind IN ('top', 'boundary', 'version', 'throwback', 'spot')),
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
    moods: dict[str, dict[str, float]]
    bpm: dict[str, tuple[float, float]]  # (bpm, confidence)
    age: dict[str, float]  # years since the like (or since added to a playlist, if not liked)

    @classmethod
    def load(cls, conn: sqlite3.Connection, track_ids: list[str]) -> Library:
        effnet = load_embeddings(conn, track_ids, EMBEDDING_MODEL)
        rows = conn.execute(
            f"""
            SELECT track_id, moods, bpm, bpm_confidence FROM audio_analysis
            WHERE moods IS NOT NULL AND track_id IN ({",".join("?" * len(track_ids))})
            """,
            track_ids,
        ).fetchall()
        rows = [r for r in rows if r[0] in effnet]
        added = dict(
            conn.execute(
                f"""
                WITH added AS (
                    SELECT track_id, added_at FROM liked
                    UNION ALL
                    SELECT track_id, added_at FROM playlist_items WHERE added_at IS NOT NULL
                )
                SELECT track_id, (julianday('now') - julianday(MIN(added_at))) / 365.25 FROM added
                WHERE track_id IN ({",".join("?" * len(track_ids))}) GROUP BY track_id
                """,
                track_ids,
            )
        )
        return cls(
            {r[0]: effnet[r[0]] for r in rows},
            {r[0]: json.loads(r[1]) for r in rows},
            {r[0]: (r[2], r[3]) for r in rows},
            {r[0]: added.get(r[0], np.inf) for r in rows},
        )

    def ids(self) -> set[str]:
        return set(self.effnet)

    @cached_property
    def center(self) -> np.ndarray:
        """Mean EffNet vector of the loaded tracks: the sound that all of them share."""
        return np.mean(list(self.effnet.values()), axis=0)


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() or 1.0)


def _unit(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norm == 0, 1.0, norm)


def _penalties(lib: Library, seeds: list[str], ids: list[str]) -> dict[str, np.ndarray]:
    """Harshness and BPM penalties for ids, relative to the range of the seed tracks."""
    harsh = lambda ts: np.array([lib.moods[t]["aggressive"] for t in ts])  # noqa: E731
    out = {"harsh": harsh(ids)}
    seed_harsh = harsh(seeds)
    harsh_limit = np.percentile(seed_harsh, HARSH_PERCENTILE)
    out["harsh_penalty"] = np.maximum(0.0, out["harsh"] - harsh_limit) / (seed_harsh.std() or 1.0)

    lo, hi = np.percentile([lib.bpm[t][0] for t in seeds], BPM_PERCENTILES)
    lo, hi = lo - BPM_MARGIN, hi + BPM_MARGIN
    bpm, confidence = np.array([lib.bpm[t] for t in ids]).T
    off_range = np.maximum.reduce([np.zeros_like(bpm), lo - bpm, bpm - hi]) / BPM_SCALE
    out["bpm_penalty"] = np.where(confidence >= MIN_BPM_CONFIDENCE, off_range, 0.0)
    return out


def signals(lib: Library, seeds: list[str], cands: list[str]) -> dict[str, np.ndarray]:
    """Raw signals, penalties, and the combined score for each candidate."""
    centroid = _unit(np.mean([lib.effnet[t] for t in seeds], axis=0) - lib.center)
    out = {"effnet": _unit(np.stack([lib.effnet[t] for t in cands]) - lib.center) @ centroid}
    out |= _penalties(lib, seeds, cands)
    out["vibe"] = _z(out["effnet"]) - out["harsh_penalty"] - out["bpm_penalty"]
    out["recency"] = 2.0 ** (-np.array([lib.age[t] for t in cands]) / RECENCY_HALF_LIFE)
    out["combined"] = out["vibe"] + RECENCY_WEIGHT * out["recency"]
    return out


def member_vibe(lib: Library, seeds: list[str], cands: list[str]) -> np.ndarray:
    """Vibe score of each seed track, on the same scale as signals(...)["vibe"] for cands.

    Each seed is scored against the centroid of the other seeds (leave one out), so a playlist's
    own tracks show what a real fit scores. The similarity is z-scored with the candidates' mean
    and std, as in signals().
    """
    vecs = np.stack([lib.effnet[t] for t in seeds])
    others = (vecs.sum(axis=0) - vecs) / max(len(seeds) - 1, 1)
    sim = np.sum(_unit(vecs - lib.center) * _unit(others - lib.center), axis=1)
    cand_sim = signals(lib, seeds, cands)["effnet"]
    pen = _penalties(lib, seeds, seeds)
    return (sim - cand_sim.mean()) / (cand_sim.std() or 1.0) - pen["harsh_penalty"] - pen["bpm_penalty"]


def reviewed(conn: sqlite3.Connection, playlist: str) -> dict[str, str]:
    return dict(
        conn.execute("SELECT track_id, verdict FROM reviews WHERE playlist = ?", (playlist,)).fetchall()
    )


def build_round(
    conn: sqlite3.Connection, lib: Library, playlist: str, positives: list[str], candidates: list[str]
) -> list[dict]:
    """Pick top, boundary, and throwback suggestions, plus other versions of playlist songs."""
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
    chosen = {int(i) for i, _ in picks}
    old = [int(i) for i in np.argsort(-sig["vibe"][: len(pool)]) if lib.age[pool[i]] > RECENCY_HALF_LIFE]
    picks += [(i, "throwback") for i in [i for i in old if i not in chosen][:THROWBACK]]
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


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'suggestions'").fetchone()[0]
    if "'spot'" not in sql:  # Rebuild: SQLite cannot change a CHECK constraint in place.
        with conn:
            conn.execute("ALTER TABLE suggestions RENAME TO suggestions_old")
            conn.execute(SCHEMA)
            conn.execute("INSERT INTO suggestions SELECT * FROM suggestions_old")
            conn.execute("DROP TABLE suggestions_old")


def save_round(conn: sqlite3.Connection, playlist: str, picks: list[dict]) -> int:
    ensure_schema(conn)
    last = conn.execute("SELECT MAX(round) FROM suggestions WHERE playlist = ?", (playlist,)).fetchone()[0]
    if last is None:  # Disco Vibes round 1 was reviewed before rounds were saved.
        last = 1 if conn.execute("SELECT 1 FROM reviews WHERE playlist = ?", (playlist,)).fetchone() else 0
    number = last + 1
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
    ensure_schema(conn)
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
