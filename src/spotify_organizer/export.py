"""Write approved suggestions to a separate private Spotify playlist.

Existing playlists are never changed. Running again adds only new approvals.
With batch=True, the whole `sort` batch for the playlist is added too (after a spot check),
except tracks reviewed as anything other than 'add'.

Known issue (2026-12): Spotify returns public=true for the new playlist, even though it was created
with public=false. A later PUT {public: false} returns 200 but changes nothing. Check visibility
in the Spotify app.
"""

import sqlite3

from spotify_organizer.api import Spotify

ADD_BATCH = 100  # Spotify limit for URIs per "add items" request.


def suggestions_name(playlist: str) -> str:
    return f"{playlist} – suggestions"


def approved(conn: sqlite3.Connection, playlist: str, batch: bool = False) -> list[str]:
    """Tracks to export, excluding tracks already in the playlist.

    Reviewed 'add' first (oldest review first). With batch, then the sort batch (best fit first),
    minus tracks with any other verdict.
    """
    conn.execute("CREATE TABLE IF NOT EXISTS sort_batches (playlist TEXT, track_id TEXT, score REAL)")
    rows = conn.execute(
        """
        WITH in_playlist AS (
            SELECT pi.track_id FROM playlist_items pi
            JOIN playlists p ON p.id = pi.playlist_id WHERE p.name = :p
        ),
        added AS (
            SELECT track_id, 0 AS part, reviewed_at AS k1, rowid AS k2 FROM reviews
            WHERE playlist = :p AND verdict = 'add'
        ),
        batch AS (
            SELECT b.track_id, 1 AS part, -b.score AS k1, 0 AS k2 FROM sort_batches b
            WHERE :batch AND b.playlist = :p
              AND b.track_id NOT IN (SELECT track_id FROM reviews WHERE playlist = :p)
        )
        SELECT track_id FROM (SELECT * FROM added UNION ALL SELECT * FROM batch)
        WHERE track_id NOT IN (SELECT track_id FROM in_playlist)
        ORDER BY part, k1, k2
        """,
        {"p": playlist, "batch": batch},
    )
    return [r[0] for r in rows]


def export_tracks(sp: Spotify, name: str, description: str, track_ids: list[str]) -> tuple[str, int]:
    """Create or reuse the user's private playlist `name`; add the tracks it lacks. Return (url, added)."""
    me = sp.get("/me")["id"]
    target = next(
        (p for p in sp.paginate("/me/playlists") if p and p["name"] == name and p["owner"]["id"] == me),
        None,
    )
    if target is None:
        target = sp.post("/me/playlists", {"name": name, "public": False, "description": description})
        present: set[str] = set()
    else:
        present = {
            (i.get("item") or i.get("track") or {}).get("id")
            for i in sp.paginate(f"/playlists/{target['id']}/items")
        }
    todo = [t for t in dict.fromkeys(track_ids) if t not in present]
    for i in range(0, len(todo), ADD_BATCH):
        uris = [f"spotify:track:{t}" for t in todo[i : i + ADD_BATCH]]
        sp.post(f"/playlists/{target['id']}/items", {"uris": uris})
    return target["external_urls"]["spotify"], len(todo)


def export_approved(
    sp: Spotify, conn: sqlite3.Connection, playlist: str, batch: bool = False
) -> tuple[str, int]:
    """Add approved suggestions (and the sort batch) to the private '<playlist> – suggestions'."""
    return export_tracks(
        sp,
        suggestions_name(playlist),
        f"Approved suggestions for {playlist}.",
        approved(conn, playlist, batch),
    )


def not_in_playlist(conn: sqlite3.Connection, playlist: str, track_ids: list[str]) -> list[str]:
    present = {
        r[0]
        for r in conn.execute(
            "SELECT pi.track_id FROM playlist_items pi "
            "JOIN playlists p ON p.id = pi.playlist_id WHERE p.name = ?",
            (playlist,),
        )
    }
    return [t for t in track_ids if t not in present]
