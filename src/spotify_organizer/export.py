"""Write approved suggestions to a separate private Spotify playlist.

Existing playlists are never changed. Running again adds only new approvals.

Known issue (2026-12): Spotify returns public=true for the new playlist, even though it was created
with public=false. A later PUT {public: false} returns 200 but changes nothing. Check visibility
in the Spotify app.
"""

import sqlite3

from spotify_organizer.api import Spotify

ADD_BATCH = 100  # Spotify limit for URIs per "add items" request.


def suggestions_name(playlist: str) -> str:
    return f"{playlist} – suggestions"


def approved(conn: sqlite3.Connection, playlist: str) -> list[str]:
    """Track IDs reviewed as 'add', oldest review first, excluding tracks already in the playlist."""
    return [
        r[0]
        for r in conn.execute(
            """
            SELECT r.track_id FROM reviews r
            WHERE r.playlist = ? AND r.verdict = 'add'
              AND r.track_id NOT IN (
                SELECT pi.track_id FROM playlist_items pi
                JOIN playlists p ON p.id = pi.playlist_id WHERE p.name = ?
              )
            ORDER BY r.reviewed_at, r.rowid
            """,
            (playlist, playlist),
        )
    ]


def export_approved(sp: Spotify, conn: sqlite3.Connection, playlist: str) -> tuple[str, int]:
    """Create or reuse the private suggestions playlist; add approvals it lacks. Return (url, added)."""
    name = suggestions_name(playlist)
    me = sp.get("/me")["id"]
    target = next(
        (p for p in sp.paginate("/me/playlists") if p and p["name"] == name and p["owner"]["id"] == me),
        None,
    )
    if target is None:
        target = sp.post(
            "/me/playlists",
            {"name": name, "public": False, "description": f"Approved suggestions for {playlist}."},
        )
        present: set[str] = set()
    else:
        present = {
            (i.get("item") or i.get("track") or {}).get("id")
            for i in sp.paginate(f"/playlists/{target['id']}/items")
        }
    todo = [t for t in approved(conn, playlist) if t not in present]
    for i in range(0, len(todo), ADD_BATCH):
        uris = [f"spotify:track:{t}" for t in todo[i : i + ADD_BATCH]]
        sp.post(f"/playlists/{target['id']}/items", {"uris": uris})
    return target["external_urls"]["spotify"], len(todo)
