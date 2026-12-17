from pathlib import Path

from spotify_organizer.db import connect
from spotify_organizer.sync import sync_liked, sync_playlists


def track(tid, **extra):
    return {
        "id": tid,
        "type": "track",
        "name": f"Song {tid}",
        "artists": [{"id": "a1", "name": "Artist"}],
        "album": {"id": "al1", "name": "Album", "release_date": "2020-01-01"},
        "duration_ms": 200000,
        "external_ids": {"isrc": f"ISRC{tid}"},
        **extra,
    }


class FakeSpotify:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def paginate(self, path, limit=50):
        self.calls.append(path)
        yield from self.pages[path]


def test_sync_liked_skips_unusable_and_replaces(tmp_path: Path):
    conn = connect(tmp_path / "db.sqlite")
    sp = FakeSpotify(
        {
            "/me/tracks": [
                {"added_at": "2026-01-02T00:00:00Z", "track": track("t1")},
                {"added_at": "2026-01-01T00:00:00Z", "track": track("local", is_local=True, id=None)},
                {"added_at": "2026-01-01T00:00:00Z", "track": None},
            ]
        }
    )
    assert sync_liked(sp, conn) == 1
    assert conn.execute("SELECT isrc FROM tracks WHERE id = 't1'").fetchone()[0] == "ISRCt1"

    sp.pages["/me/tracks"] = [{"added_at": "2026-02-01T00:00:00Z", "track": track("t2")}]
    sync_liked(sp, conn)
    assert [r[0] for r in conn.execute("SELECT track_id FROM liked")] == ["t2"]


def test_sync_playlists_uses_snapshot_and_item_field(tmp_path: Path):
    conn = connect(tmp_path / "db.sqlite")
    pl = {"id": "p1", "name": "Disco Vibes", "owner": {"id": "me"}, "snapshot_id": "s1"}
    sp = FakeSpotify(
        {
            "/me/playlists": [pl],
            "/playlists/p1/items": [
                {"added_at": "2026-01-01T00:00:00Z", "item": track("t1")},
                {"added_at": "2026-01-01T00:00:00Z", "track": track("t2")},
                {"added_at": "2026-01-01T00:00:00Z", "item": {"id": "e1", "type": "episode"}},
            ],
        }
    )
    sync_playlists(sp, conn)
    assert conn.execute("SELECT COUNT(*) FROM playlist_items").fetchone()[0] == 2

    sync_playlists(sp, conn)  # Same snapshot: items are not fetched again.
    assert sp.calls.count("/playlists/p1/items") == 1

    sp.pages["/me/playlists"] = []  # Playlist removed on Spotify.
    sync_playlists(sp, conn)
    assert conn.execute("SELECT COUNT(*) FROM playlist_items").fetchone()[0] == 0
