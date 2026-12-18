"""Command line: `spotify-organizer login | sync | stats | experiment`."""

import argparse
import json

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


def run_experiment(playlist: str, sample: int, days: int, seed: int, folds: int) -> None:
    from spotify_organizer import experiment as ex
    from spotify_organizer.audio import EMBEDDING_MODEL, analyze_tracks, download_previews
    from spotify_organizer.db import connect
    from spotify_organizer.deezer import match_tracks

    conn = connect()
    tracks = ex.select_tracks(conn, playlist, sample, days, seed)
    every = tracks.positives + tracks.candidates
    print(
        f"{playlist}: {len(tracks.positives)} tracks. Candidates: {len(tracks.candidates)} likes ({days}d)."
    )
    match_tracks(conn, every)
    download_previews(conn, every)
    analyze_tracks(conn, every)

    vectors = ex.load_embeddings(conn, every, EMBEDDING_MODEL)
    n_pos = sum(t in vectors for t in tracks.positives)
    n_neg = sum(t in vectors for t in tracks.candidates)
    print(f"\nEmbedded: {n_pos} positives, {n_neg} candidates. {folds}-fold cross-validation:")
    print(f"  {'method':<9} {'R-precision':>11} {'recall@50':>10} {'AUC':>6}")
    for method, m in ex.cross_validate(vectors, tracks, folds, seed).items():
        print(f"  {method:<9} {m['r_precision']:>11.2f} {m['recall_at_50']:>10.2f} {m['auc']:>6.2f}")

    print(f"\n{playlist}: most common top Discogs style")
    for style, count in ex.style_profile(conn, [t for t in tracks.positives if t in vectors]):
        print(f"  {count:>4}  {style}")

    print("\nTop candidates (kNN similarity to the playlist):")
    for sim, r in ex.suggestions(conn, vectors, tracks, 20):
        artists = ", ".join(a["name"] for a in json.loads(r["artists"]))
        style = json.loads(r["styles"])[0][0]
        key = f"{r['key']}{r['scale'][:3]}"
        print(f"  {sim:.3f}  {r['bpm']:>5.1f} {key:<6} {artists} - {r['name']}  [{style}]")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="spotify-organizer")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("login", help="Log in to Spotify")
    commands.add_parser("sync", help="Copy Liked Songs and playlists into SQLite")
    commands.add_parser("stats", help="Show library counts")
    ex = commands.add_parser("experiment", help="Test audio embeddings on one playlist")
    ex.add_argument("--playlist", default="Disco Vibes")
    ex.add_argument("--sample", type=int, default=200, help="Number of recent likes to use as candidates")
    ex.add_argument("--days", type=int, default=365, help="Sample likes added within this many days")
    ex.add_argument("--seed", type=int, default=0)
    ex.add_argument("--folds", type=int, default=5)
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
    elif args.command == "experiment":
        run_experiment(args.playlist, args.sample, args.days, args.seed, args.folds)
    else:
        stats()
