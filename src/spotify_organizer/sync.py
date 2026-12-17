"""Copy Liked Songs and playlists from Spotify into SQLite."""

import sqlite3

import httpx

from spotify_organizer.api import Spotify
from spotify_organizer.db import upsert_track


def usable_track(track: dict | None) -> bool:
    """True for catalog tracks. False for episodes, local files, and removed items."""
    return bool(
        track and track.get("type", "track") == "track" and track.get("id") and not track.get("is_local")
    )


def sync_liked(sp: Spotify, conn: sqlite3.Connection) -> int:
    """Replace the liked table with the current Liked Songs. Unliked songs drop out."""
    rows = []
    for i, saved in enumerate(sp.paginate("/me/tracks"), start=1):
        if usable_track(saved.get("track")):
            rows.append((saved["track"], saved["added_at"]))
        if i % 1000 == 0:
            print(f"  {i} liked songs fetched")
    with conn:
        for track, _ in rows:
            upsert_track(conn, track)
        conn.execute("DELETE FROM liked")
        conn.executemany(
            "INSERT OR REPLACE INTO liked (track_id, added_at) VALUES (?, ?)",
            [(track["id"], added_at) for track, added_at in rows],
        )
    return len(rows)


def playlist_entry_track(entry: dict) -> dict | None:
    # `track` is deprecated in favor of `item`. Accept both.
    return entry.get("item") or entry.get("track")


def sync_playlist_items(sp: Spotify, conn: sqlite3.Connection, playlist_id: str) -> int:
    entries = list(sp.paginate(f"/playlists/{playlist_id}/items"))
    with conn:
        conn.execute("DELETE FROM playlist_items WHERE playlist_id = ?", (playlist_id,))
        count = 0
        for position, entry in enumerate(entries):
            track = playlist_entry_track(entry)
            if not usable_track(track):
                continue
            upsert_track(conn, track)
            conn.execute(
                "INSERT INTO playlist_items (playlist_id, position, track_id, added_at) VALUES (?, ?, ?, ?)",
                (playlist_id, position, track["id"], entry.get("added_at")),
            )
            count += 1
        conn.execute("UPDATE playlists SET synced = 1 WHERE id = ?", (playlist_id,))
    return count


def sync_playlists(sp: Spotify, conn: sqlite3.Connection) -> None:
    """Sync the playlist list. Fetch items only for playlists whose snapshot changed."""
    remote = list(sp.paginate("/me/playlists"))
    with conn:
        for p in remote:
            conn.execute(
                """
                INSERT INTO playlists (id, name, owner_id, snapshot_id, synced)
                VALUES (?, ?, ?, ?, 0)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name, owner_id = excluded.owner_id,
                    synced = CASE WHEN playlists.snapshot_id = excluded.snapshot_id
                                  THEN playlists.synced ELSE 0 END,
                    snapshot_id = excluded.snapshot_id
                """,
                (p["id"], p["name"], (p.get("owner") or {}).get("id"), p.get("snapshot_id")),
            )
        conn.execute("CREATE TEMP TABLE IF NOT EXISTS remote_ids (id TEXT PRIMARY KEY)")
        conn.execute("DELETE FROM remote_ids")
        conn.executemany("INSERT OR IGNORE INTO remote_ids VALUES (?)", [(p["id"],) for p in remote])
        conn.execute("DELETE FROM playlists WHERE id NOT IN (SELECT id FROM remote_ids)")

    stale = conn.execute("SELECT id, name FROM playlists WHERE synced = 0 ORDER BY name").fetchall()
    print(f"{len(remote)} playlists, {len(stale)} changed since last sync")
    for row in stale:
        try:
            count = sync_playlist_items(sp, conn, row["id"])
            print(f"  {row['name']}: {count} tracks")
        except httpx.HTTPStatusError as e:
            # Spotify-owned editorial playlists return 404. Others can return 403.
            print(f"  {row['name']}: skipped ({e.response.status_code})")
