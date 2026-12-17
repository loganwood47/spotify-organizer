from pathlib import Path

from spotify_organizer.db import connect, upsert_track
from spotify_organizer.deezer import match_tracks
from tests.test_sync import track


class FakeDeezer:
    def by_isrc(self, isrc):
        return {"id": 1, "preview": "https://p", "bpm": 120.0} if isrc == "ISRCt1" else None

    def search(self, artist, title):
        return {"id": 2, "preview": "", "bpm": 0} if title == "Song t2" else None


def test_match_tracks_methods_and_skips_matched(tmp_path: Path):
    conn = connect(tmp_path / "db.sqlite")
    for tid in ("t1", "t2", "t3"):
        upsert_track(conn, track(tid))
    match_tracks(conn, ["t1", "t2", "t3"], FakeDeezer())
    rows = {r["track_id"]: tuple(r)[1:4] for r in conn.execute("SELECT * FROM deezer_matches")}
    assert rows == {"t1": ("isrc", 1, 1), "t2": ("search", 2, 0), "t3": ("none", None, 0)}

    match_tracks(conn, ["t1", "t2", "t3"], None)  # All matched: no Deezer calls are made.
