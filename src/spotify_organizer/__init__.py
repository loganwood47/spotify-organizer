"""Command line: `spotify-organizer login | sync | stats | deezer-match`."""

import argparse
import random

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


def deezer_match(playlist: str, recent_sample: int, days: int, seed: int) -> None:
    from spotify_organizer.db import connect
    from spotify_organizer.deezer import match_tracks

    conn = connect()
    in_playlist = [
        r[0]
        for r in conn.execute(
            """
            SELECT DISTINCT pi.track_id FROM playlist_items pi
            JOIN playlists p ON p.id = pi.playlist_id WHERE p.name = ?
            """,
            (playlist,),
        )
    ]
    if not in_playlist:
        raise SystemExit(f"No tracks found for playlist {playlist!r}. Run sync, and check the name.")
    recent = [
        r[0]
        for r in conn.execute(
            "SELECT track_id FROM liked WHERE added_at >= datetime('now', ?) ORDER BY track_id",
            (f"-{days} days",),
        )
        if r[0] not in set(in_playlist)
    ]
    sample = random.Random(seed).sample(recent, min(recent_sample, len(recent)))
    print(f"{playlist}: {len(in_playlist)} tracks. Sample: {len(sample)} of {len(recent)} recent likes.")
    match_tracks(conn, in_playlist + sample)

    for label, ids in ((playlist, in_playlist), (f"Recent likes sample ({days}d)", sample)):
        rows = conn.execute(
            f"""
            SELECT method, COUNT(*) AS n, SUM(has_preview) AS previews, SUM(bpm > 0) AS with_bpm
            FROM deezer_matches WHERE track_id IN ({",".join("?" * len(ids))})
            GROUP BY method ORDER BY method
            """,
            ids,
        ).fetchall()
        print(f"\n{label} (n={len(ids)})")
        for r in rows:
            previews, bpm = r["previews"] or 0, r["with_bpm"] or 0
            print(f"  {r['method']:<7} {r['n']:>4} tracks, {previews:>4} previews, {bpm:>4} BPM")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="spotify-organizer")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("login", help="Log in to Spotify")
    commands.add_parser("sync", help="Copy Liked Songs and playlists into SQLite")
    commands.add_parser("stats", help="Show library counts")
    dm = commands.add_parser("deezer-match", help="Match a playlist and a sample of recent likes on Deezer")
    dm.add_argument("--playlist", default="Disco Vibes")
    dm.add_argument("--recent-sample", type=int, default=200)
    dm.add_argument("--days", type=int, default=365)
    dm.add_argument("--seed", type=int, default=0)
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
    elif args.command == "deezer-match":
        deezer_match(args.playlist, args.recent_sample, args.days, args.seed)
    else:
        stats()
