"""Command line: `spotify-organizer login | sync | stats | suggest | review | export | analyze`."""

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


def print_round(conn, picks: list[dict]) -> None:
    for pos, p in enumerate(picks, start=1):
        r = conn.execute(
            """
            SELECT t.name, t.artists, a.bpm, a.styles FROM tracks t
            JOIN audio_analysis a ON a.track_id = t.id WHERE t.id = ?
            """,
            (p["track_id"],),
        ).fetchone()
        artists = ", ".join(a["name"] for a in json.loads(r["artists"]))
        style = json.loads(r["styles"])[0][0].split("---")[-1]
        s = p["signals"]
        rank_note = f"rank {p['rank'] + 1}" if p["rank"] is not None else ""
        print(
            f"  {pos:>2}. {p['kind']:<9} sim {s['effnet']:.2f} harsh {s['harsh']:.2f} "
            f"{r['bpm']:>5.1f}  {artists} - {r['name']}  [{style}] {rank_note}"
        )


def suggest(playlist: str, days: int, folds: int, seed: int) -> None:
    import numpy as np

    from spotify_organizer import rank
    from spotify_organizer.audio import analyze_tracks, download_previews
    from spotify_organizer.db import connect
    from spotify_organizer.deezer import match_tracks
    from spotify_organizer.experiment import auc, cross_validate, select_tracks

    conn = connect()
    tracks = select_tracks(conn, playlist, None, days=None, seed=seed)  # Rounds draw from all likes.
    every = tracks.positives + tracks.candidates
    print(f"{playlist}: {len(tracks.positives)} tracks. Candidates: {len(tracks.candidates)} likes.")
    match_tracks(conn, every)
    download_previews(conn, every)
    analyze_tracks(conn, every)
    lib = rank.Library.load(conn, every)

    positives = [t for t in tracks.positives if t in lib.ids()]
    negatives = [t for t in tracks.candidates if t in lib.ids() and lib.age[t] * 365.25 <= days]

    def cv_signals(seeds: list[str], cands: list[str]) -> dict:
        sig = rank.signals(lib, seeds, cands)
        sig["low_harsh"] = -sig.pop("harsh")
        sig["in_bpm_range"] = -sig.pop("bpm_penalty")
        del sig["harsh_penalty"], sig["recency"]
        return sig

    print(
        f"\n{folds}-fold holdout: {len(positives)} playlist tracks hidden among "
        f"{len(negatives)} likes from the last {days} days"
    )
    print(f"  {'signal':<10} {'R-precision':>11} {'recall@50':>10} {'AUC':>6}")
    for name, m in cross_validate(cv_signals, positives, negatives, folds, seed).items():
        print(f"  {name:<10} {m['r_precision']:>11.2f} {m['recall_at_50']:>10.2f} {m['auc']:>6.2f}")

    labels = {t: v for t, v in rank.reviewed(conn, playlist).items() if t in lib.ids() and v != "borderline"}
    if labels:
        ids = list(labels)
        sig = cv_signals(positives, ids)
        for label, truth in [
            ("vibe fit (add + fit_dislike vs no)", np.array([labels[t] != "no" for t in ids])),
            ("would add (add vs rest)", np.array([labels[t] == "add" for t in ids])),
        ]:
            print(f"\nPrevious reviews, {label}, n={len(ids)}: AUC per signal")
            print("  " + "  ".join(f"{name} {auc(v, truth):.2f}" for name, v in sig.items()))

    picks = rank.build_round(conn, lib, playlist, tracks.positives, tracks.candidates)
    number = rank.save_round(conn, playlist, picks)
    print(f"\nRound {number} for {playlist}. Record with: spotify-organizer review 1=add 2=no:too dark ...")
    print_round(conn, picks)


def run_sort(names: list[str] | None, days: int) -> None:
    from spotify_organizer import sort as sorter
    from spotify_organizer.db import connect

    conn = connect()
    if names:
        sorter.set_targets(conn, names)
    batches, cands = sorter.run(conn, days)
    fits = {t for b in batches for t, _ in b.picks}
    print(f"\n{len(cands)} analyzed likes from the last {days} days are in no playlist.")
    print(f"{len(fits)} fit at least one target; {len(cands) - len(fits)} fit none.\n")
    print(f"  {'playlist':<24} {'tracks':>6} {'batch':>6}")
    for b in sorted(batches, key=lambda b: -len(b.picks)):
        print(f"  {b.playlist:<24} {b.seeds:>6} {len(b.picks):>6}")
    for b in batches:
        if b.spot:
            print(f"\n{b.playlist}: spot-check round {b.round} ({len(b.picks)} in batch)")
            print_round(conn, b.spot)


def run_discover(days: int) -> None:
    import json

    from spotify_organizer import discover
    from spotify_organizer.db import connect

    conn = connect()
    for c in discover.run(conn, days):
        closest = ", ".join(f"{p} {s:.2f}" for p, s in c.closest)
        overlap = ", ".join(f"{p} {n}" for p, n in c.in_playlists)
        print(
            f"\nCluster {c.number}: {len(c.tracks)} tracks. "
            f"Closest playlists: {closest}. Already in: {overlap or '-'}"
        )
        for t in c.tracks[:6]:
            r = conn.execute("SELECT name, artists FROM tracks WHERE id = ?", (t,)).fetchone()
            print(f"    {', '.join(a['name'] for a in json.loads(r['artists'])[:2])} - {r['name']}")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="spotify-organizer")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("login", help="Log in to Spotify")
    commands.add_parser("sync", help="Copy Liked Songs and playlists into SQLite")
    commands.add_parser("stats", help="Show library counts")
    sg = commands.add_parser("suggest", help="Evaluate signals and save a round of suggestions to review")
    sg.add_argument("--playlist", default="Disco Vibes")
    sg.add_argument(
        "--days",
        type=int,
        default=1095,
        help="Holdout test pool: likes added within this many days (current taste)",
    )
    sg.add_argument("--folds", type=int, default=5)
    sg.add_argument("--seed", type=int, default=0)
    exp = commands.add_parser(
        "export", help="Add approved suggestions to a private '<playlist> – suggestions'"
    )
    exp.add_argument("--playlist", nargs="+", default=["Disco Vibes"])
    exp.add_argument(
        "--batch", action="store_true", help="Also add the whole sort batch (after a spot check)"
    )
    commands.add_parser("analyze", help="Match, download, and analyze every liked song (slow, resumable)")
    so = commands.add_parser("sort", help="Place recent unplaylisted likes into target playlists")
    so.add_argument("--targets", nargs="+", help="Set the target playlists (saved for later runs)")
    so.add_argument("--days", type=int, default=1095, help="Sort likes added within this many days")
    ds = commands.add_parser("discover", help="Cluster recent likes to propose new playlists")
    ds.add_argument("--days", type=int, default=1095)
    ec = commands.add_parser("export-cluster", help="Write a saved cluster to a private playlist")
    ec.add_argument("--cluster", type=int, required=True)
    group = ec.add_mutually_exclusive_group(required=True)
    group.add_argument("--name", help="Name of a new private playlist")
    group.add_argument("--suggest-for", help="Add to '<playlist> – suggestions', minus its tracks")
    rv = commands.add_parser("review", help="Record reviews for the latest suggestion round")
    rv.add_argument(
        "entries", nargs="+", help="POSITION=VERDICT[:note]; verdict: add|borderline|fit_dislike|no"
    )
    rv.add_argument("--playlist", default="Disco Vibes")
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
    elif args.command == "suggest":
        suggest(args.playlist, args.days, args.folds, args.seed)
    elif args.command == "export":
        from spotify_organizer.api import Spotify
        from spotify_organizer.db import connect
        from spotify_organizer.export import export_approved, suggestions_name

        sp, conn = Spotify(), connect()
        for playlist in args.playlist:
            url, added = export_approved(sp, conn, playlist, args.batch)
            print(f"Added {added} tracks to {suggestions_name(playlist)!r}: {url}")
    elif args.command == "analyze":
        from spotify_organizer.api import Spotify
        from spotify_organizer.audio import analyze_tracks, download_previews
        from spotify_organizer.db import connect
        from spotify_organizer.deezer import match_tracks

        conn = connect()
        every = [r[0] for r in conn.execute("SELECT track_id FROM liked ORDER BY added_at DESC")]
        # Playlists the user owns are taste seeds. Followed playlists (often huge) are skipped.
        me = Spotify().get("/me")["id"]
        every += [
            r[0]
            for r in conn.execute(
                """
                SELECT DISTINCT pi.track_id FROM playlist_items pi
                JOIN playlists p ON p.id = pi.playlist_id WHERE p.owner_id = ?
                """,
                (me,),
            )
        ]
        every = list(dict.fromkeys(every))
        match_tracks(conn, every)
        download_previews(conn, every)
        analyze_tracks(conn, every)
    elif args.command == "sort":
        run_sort(args.targets, args.days)
    elif args.command == "discover":
        run_discover(args.days)
    elif args.command == "export-cluster":
        from spotify_organizer.api import Spotify
        from spotify_organizer.db import connect
        from spotify_organizer.discover import cluster_tracks
        from spotify_organizer.export import export_tracks, not_in_playlist, suggestions_name

        conn = connect()
        tracks = cluster_tracks(conn, args.cluster)
        if args.suggest_for:
            name = suggestions_name(args.suggest_for)
            tracks, note = (
                not_in_playlist(conn, args.suggest_for, tracks),
                f"Suggestions for {args.suggest_for}.",
            )
        else:
            name, note = args.name, "Group of liked songs found by spotify-organizer discover."
        url, added = export_tracks(Spotify(), name, note, tracks)
        print(f"Added {added} tracks to {name!r}: {url}")
    elif args.command == "review":
        from spotify_organizer.db import connect
        from spotify_organizer.rank import record_reviews

        number = record_reviews(connect(), args.playlist, args.entries)
        print(f"Recorded {len(args.entries)} reviews for round {number}.")
    else:
        stats()
