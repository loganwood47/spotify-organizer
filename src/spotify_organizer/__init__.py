"""Command line: `spotify-organizer login | sync | stats`."""

import argparse

from dotenv import load_dotenv

STATS_QUERIES = {
    "Liked songs": "SELECT COUNT(*) FROM liked",
    "Liked songs in no playlist": """
        SELECT COUNT(*) FROM liked
        WHERE track_id NOT IN (SELECT track_id FROM playlist_items)
    """,
    "Liked songs with ISRC": """
        SELECT COUNT(*) FROM liked JOIN tracks ON tracks.id = liked.track_id
        WHERE tracks.isrc IS NOT NULL
    """,
    "Playlists": "SELECT COUNT(*) FROM playlists",
}


def stats() -> None:
    from spotify_organizer.db import connect

    conn = connect()
    for label, sql in STATS_QUERIES.items():
        print(f"{label}: {conn.execute(sql).fetchone()[0]}")
    print("\nPlaylists by size (tracks, of which liked):")
    rows = conn.execute(
        """
        WITH sizes AS (
            SELECT playlist_id, COUNT(*) AS tracks,
                   SUM(track_id IN (SELECT track_id FROM liked)) AS liked
            FROM playlist_items GROUP BY playlist_id
        )
        SELECT p.name, COALESCE(s.tracks, 0) AS tracks, COALESCE(s.liked, 0) AS liked
        FROM playlists p LEFT JOIN sizes s ON s.playlist_id = p.id
        ORDER BY tracks DESC
        """
    )
    for row in rows:
        print(f"  {row['tracks']:>5} {row['liked']:>5}  {row['name']}")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="spotify-organizer")
    parser.add_argument("command", choices=["login", "sync", "stats"])
    args = parser.parse_args()

    if args.command == "login":
        from spotify_organizer.auth import login

        login()
        print("Logged in. Token saved to .cache.nosync/token.json.")
    elif args.command == "sync":
        from spotify_organizer.api import Spotify
        from spotify_organizer.db import connect
        from spotify_organizer.sync import sync_liked, sync_playlists

        sp, conn = Spotify(), connect()
        print(f"Liked songs: {sync_liked(sp, conn)}")
        sync_playlists(sp, conn)
    else:
        stats()
