"""Match tracks to Deezer by ISRC, to get 30-second previews and BPM.

Deezer preview URLs are signed and expire, so we store the Deezer track ID
and request a fresh preview URL when we download audio.
"""

import json
import sqlite3
import time

import httpx

API = "https://api.deezer.com"
# Deezer allows about 50 requests per 5 seconds.
MIN_INTERVAL = 0.12

SCHEMA = """
CREATE TABLE IF NOT EXISTS deezer_matches (
    track_id    TEXT PRIMARY KEY REFERENCES tracks(id),
    method      TEXT NOT NULL,   -- 'isrc', 'search', or 'none'
    deezer_id   INTEGER,
    has_preview INTEGER NOT NULL DEFAULT 0,
    bpm         REAL,            -- 0 or NULL means Deezer has no BPM
    raw         TEXT,
    matched_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class Deezer:
    def __init__(self) -> None:
        self._http = httpx.Client(base_url=API, timeout=20)
        self._last = 0.0

    def get(self, path: str, params: dict | None = None) -> dict | None:
        """Return the JSON body, or None when Deezer has no data (error 800)."""
        for attempt in range(5):
            time.sleep(max(0.0, self._last + MIN_INTERVAL - time.monotonic()))
            self._last = time.monotonic()
            response = self._http.get(path, params=params)
            response.raise_for_status()
            body = response.json()
            error = body.get("error") if isinstance(body, dict) else None
            if not error:
                return body
            if error.get("code") == 800:
                return None
            if error.get("code") == 4:  # Quota exceeded.
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"Deezer error on {path}: {error}")
        raise RuntimeError(f"Deezer quota still exceeded on {path}")

    def by_isrc(self, isrc: str) -> dict | None:
        return self.get(f"/track/isrc:{isrc}")

    def search(self, artist: str, title: str) -> dict | None:
        body = self.get("/search", {"q": f'artist:"{artist}" track:"{title}"', "limit": 1})
        hits = (body or {}).get("data") or []
        return self.get(f"/track/{hits[0]['id']}") if hits else None


def match_tracks(conn: sqlite3.Connection, track_ids: list[str], dz: Deezer | None = None) -> None:
    """Match each track not matched yet. Try ISRC first, then artist + title search."""
    dz = dz or Deezer()
    conn.executescript(SCHEMA)
    todo = conn.execute(
        f"""
        SELECT id, name, isrc, artists FROM tracks
        WHERE id IN ({",".join("?" * len(track_ids))})
          AND id NOT IN (SELECT track_id FROM deezer_matches)
        """,
        track_ids,
    ).fetchall()
    print(f"Matching {len(todo)} tracks on Deezer ({len(track_ids) - len(todo)} already matched)")
    for i, row in enumerate(todo, start=1):
        method, found = "none", None
        if row["isrc"]:
            found = dz.by_isrc(row["isrc"])
            method = "isrc" if found else "none"
        if not found:
            found = dz.search(json.loads(row["artists"])[0]["name"], row["name"])
            method = "search" if found else "none"
        with conn:
            conn.execute(
                """
                INSERT INTO deezer_matches (track_id, method, deezer_id, has_preview, bpm, raw)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    row["id"],
                    method,
                    found and found["id"],
                    int(bool(found and found.get("preview"))),
                    found and found.get("bpm"),
                    found and json.dumps(found),
                ),
            )
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}")
