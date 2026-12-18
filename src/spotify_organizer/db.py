"""SQLite storage for tracks, liked songs, and playlists."""

import json
import sqlite3
from pathlib import Path

DB_PATH = Path("data.nosync/library.sqlite")

SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    artists      TEXT NOT NULL,  -- JSON list of {id, name}
    album_id     TEXT,
    album_name   TEXT,
    release_date TEXT,
    duration_ms  INTEGER,
    popularity   INTEGER,
    explicit     INTEGER,
    isrc         TEXT,
    raw          TEXT NOT NULL   -- full track JSON, for fields we have not mapped yet
);
CREATE INDEX IF NOT EXISTS tracks_isrc ON tracks(isrc);

CREATE TABLE IF NOT EXISTS liked (
    track_id TEXT PRIMARY KEY REFERENCES tracks(id),
    added_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS playlists (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    owner_id    TEXT,
    snapshot_id TEXT,
    synced      INTEGER NOT NULL DEFAULT 0  -- 1 when items match snapshot_id
);

-- Human judgments of suggestions. Ground truth for evaluation.
-- verdict: add | borderline | fit_dislike (vibe fits, user dislikes the song) | no
CREATE TABLE IF NOT EXISTS reviews (
    track_id    TEXT NOT NULL REFERENCES tracks(id),
    playlist    TEXT NOT NULL,
    verdict     TEXT NOT NULL CHECK (verdict IN ('add', 'borderline', 'fit_dislike', 'no')),
    note        TEXT,
    reviewed_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (track_id, playlist)
);

CREATE TABLE IF NOT EXISTS playlist_items (
    playlist_id TEXT NOT NULL REFERENCES playlists(id) ON DELETE CASCADE,
    position    INTEGER NOT NULL,
    track_id    TEXT NOT NULL REFERENCES tracks(id),
    added_at    TEXT,
    PRIMARY KEY (playlist_id, position)
);
CREATE INDEX IF NOT EXISTS playlist_items_track ON playlist_items(track_id);
"""


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def upsert_track(conn: sqlite3.Connection, track: dict) -> None:
    album = track.get("album") or {}
    conn.execute(
        """
        INSERT INTO tracks (id, name, artists, album_id, album_name, release_date,
                            duration_ms, popularity, explicit, isrc, raw)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            name = excluded.name, artists = excluded.artists,
            album_id = excluded.album_id, album_name = excluded.album_name,
            release_date = excluded.release_date, duration_ms = excluded.duration_ms,
            popularity = excluded.popularity, explicit = excluded.explicit,
            isrc = excluded.isrc, raw = excluded.raw
        """,
        (
            track["id"],
            track["name"],
            json.dumps([{"id": a.get("id"), "name": a["name"]} for a in track["artists"]]),
            album.get("id"),
            album.get("name"),
            album.get("release_date"),
            track.get("duration_ms"),
            track.get("popularity"),
            int(bool(track.get("explicit"))),
            (track.get("external_ids") or {}).get("isrc"),
            json.dumps(track),
        ),
    )
