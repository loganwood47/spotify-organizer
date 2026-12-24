"""Place recent liked songs that are in no playlist into the playlists where they fit.

Each candidate gets a member percentile per playlist: the share of the playlist's own tracks that
score below it. Each track is scored against the other tracks of the playlist (leave one out), so
the playlist itself shows what a real fit scores. A loosely curated playlist has low member scores
and accepts more. A tightly curated one accepts less.

A candidate goes to its best MAX_PLAYLISTS playlists by member percentile, if the percentile is at
least MIN_PERCENTILE (as typical as the playlist's median track). Playlists with fewer than
MIN_TRACKS analyzed tracks are skipped: their score spread is too noisy to set a bar. In the first
run, a 25th-percentile bar with no per-song limit placed 746 of 780 songs, avg 3 playlists each,
and a 14-track playlist took 514.

Each playlist gets a spot-check round (SPOT_CHECK picks, from the best fit down to the bar), saved
as a normal suggestion round, so `review` works.
"""

import sqlite3
from dataclasses import dataclass, field

import numpy as np

from spotify_organizer import rank

MIN_PERCENTILE, MAX_PLAYLISTS, MIN_TRACKS = 0.5, 2, 15
SPOT_CHECK = 10

SCHEMA = """
CREATE TABLE IF NOT EXISTS sort_targets (
    playlist TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS sort_batches (
    playlist TEXT NOT NULL,
    track_id TEXT NOT NULL REFERENCES tracks(id),
    score    REAL NOT NULL,
    PRIMARY KEY (playlist, track_id)
);
"""


@dataclass
class Batch:
    playlist: str
    seeds: int
    picks: list[tuple[str, float]]  # (track_id, member percentile), best first
    signals: dict[str, dict[str, float]]  # track_id -> {effnet, harsh, vibe, percentile}
    spot: list[dict] = field(default_factory=list)  # spot-check picks, as saved in the round
    round: int | None = None


def set_targets(conn: sqlite3.Connection, names: list[str]) -> list[str]:
    """Replace the target playlists. Names match case-insensitively; unknown names stop the run."""
    conn.executescript(SCHEMA)
    known = {r[0].casefold(): r[0] for r in conn.execute("SELECT name FROM playlists")}
    missing = [n for n in names if n.casefold() not in known]
    if missing:
        raise SystemExit(f"Unknown playlists: {', '.join(missing)}")
    with conn:
        conn.execute("DELETE FROM sort_targets")
        conn.executemany("INSERT INTO sort_targets VALUES (?)", [(known[n.casefold()],) for n in names])
    return [known[n.casefold()] for n in names]


def targets(conn: sqlite3.Connection) -> list[str]:
    conn.executescript(SCHEMA)
    return [r[0] for r in conn.execute("SELECT playlist FROM sort_targets ORDER BY playlist")]


def candidates(conn: sqlite3.Connection, playlists: list[str], days: int) -> list[str]:
    """Likes added in the last `days` days that are in no playlist owned by the targets' owner."""
    marks = ",".join("?" * len(playlists))
    return [
        r[0]
        for r in conn.execute(
            f"""
            WITH owners AS (SELECT DISTINCT owner_id FROM playlists WHERE name IN ({marks})),
            sorted AS (
                SELECT pi.track_id FROM playlist_items pi
                JOIN playlists p ON p.id = pi.playlist_id
                WHERE p.owner_id IN (SELECT owner_id FROM owners)
            )
            SELECT track_id FROM liked
            WHERE added_at >= datetime('now', ?) AND track_id NOT IN (SELECT track_id FROM sorted)
            ORDER BY track_id
            """,
            [*playlists, f"-{days} days"],
        )
    ]


def playlist_tracks(conn: sqlite3.Connection, playlist: str) -> list[str]:
    return [
        r[0]
        for r in conn.execute(
            """
            SELECT DISTINCT pi.track_id FROM playlist_items pi
            JOIN playlists p ON p.id = pi.playlist_id WHERE p.name = ? ORDER BY pi.track_id
            """,
            (playlist,),
        )
    ]


def score(lib: rank.Library, seeds: list[str], cands: list[str]) -> dict[str, np.ndarray]:
    """Signals for the candidates, plus their member percentile in the playlist."""
    sig = rank.signals(lib, seeds, cands)
    members = np.sort(rank.member_vibe(lib, seeds, cands))
    sig["percentile"] = np.searchsorted(members, sig["vibe"]) / len(members)
    return sig


def assign(scores: dict[str, dict[str, np.ndarray]], cands: list[str]) -> list[Batch]:
    """Give each candidate to its best MAX_PLAYLISTS playlists at or above MIN_PERCENTILE."""
    playlists = list(scores)
    pct = np.stack([scores[p]["percentile"] for p in playlists])  # playlists x candidates
    best = np.argsort(-pct, axis=0, kind="stable")[:MAX_PLAYLISTS]
    keep = np.zeros_like(pct, dtype=bool)
    for row in best:
        keep[row, np.arange(len(cands))] = True
    keep &= pct >= MIN_PERCENTILE
    batches = []
    for i, p in enumerate(playlists):
        sig = scores[p]
        order = [j for j in np.lexsort((-sig["vibe"], -pct[i])) if keep[i, j]]
        batches.append(
            Batch(
                p,
                0,
                [(cands[j], float(pct[i, j])) for j in order],
                {
                    cands[j]: {
                        k: round(float(sig[k][j]), 4) for k in ("effnet", "harsh", "vibe", "percentile")
                    }
                    for j in order
                },
            )
        )
    return batches


def spot_check(batch: Batch, done: set[str]) -> list[dict]:
    """Up to SPOT_CHECK unreviewed picks, spread evenly from the best fit down to the cutoff."""
    pool = [(rank_, t, s) for rank_, (t, s) in enumerate(batch.picks) if t not in done]
    if not pool:
        return []
    idx = sorted(set(np.linspace(0, len(pool) - 1, min(SPOT_CHECK, len(pool))).round().astype(int)))
    return [
        {"track_id": t, "kind": "spot", "rank": r, "score": s, "signals": batch.signals[t]}
        for r, t, s in (pool[i] for i in idx)
    ]


def save_batch(conn: sqlite3.Connection, batch: Batch) -> None:
    conn.executescript(SCHEMA)
    with conn:
        conn.execute("DELETE FROM sort_batches WHERE playlist = ?", (batch.playlist,))
        conn.executemany(
            "INSERT INTO sort_batches VALUES (?, ?, ?)", [(batch.playlist, t, s) for t, s in batch.picks]
        )


def run(conn: sqlite3.Connection, days: int) -> tuple[list[Batch], list[str]]:
    """Build and save a batch and a spot-check round per target. Return batches and the candidates."""
    playlists = targets(conn)
    if not playlists:
        raise SystemExit('No target playlists. Run: spotify-organizer sort --targets "Disco Vibes" ...')
    seeds_of = {p: playlist_tracks(conn, p) for p in playlists}
    cands = candidates(conn, playlists, days)
    lib = rank.Library.load(conn, list({t for s in seeds_of.values() for t in s} | set(cands)))
    cands = [t for t in cands if t in lib.ids()]
    scores, sizes = {}, {}
    for p in playlists:
        seeds = [t for t in seeds_of[p] if t in lib.ids()]
        if len(seeds) < MIN_TRACKS:
            print(f"  skip {p}: only {len(seeds)} analyzed tracks (need {MIN_TRACKS})")
            continue
        scores[p], sizes[p] = score(lib, seeds, cands), len(seeds)
    batches = assign(scores, cands)
    for batch in batches:
        batch.seeds = sizes[batch.playlist]
        save_batch(conn, batch)
        batch.spot = spot_check(batch, set(rank.reviewed(conn, batch.playlist)))
        if batch.spot:
            batch.round = rank.save_round(conn, batch.playlist, batch.spot)
    return batches, cands
