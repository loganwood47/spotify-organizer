from pathlib import Path

from spotify_organizer.db import connect, upsert_track
from spotify_organizer.export import approved, export_approved
from tests.test_sync import track


class FakeSpotify:
    def __init__(self):
        self.playlists, self.items, self.posts = [], {}, []

    def get(self, path, params=None):
        return {"id": "me"}

    def paginate(self, path, limit=50):
        if path == "/me/playlists":
            yield from self.playlists
        else:
            yield from ({"item": {"id": t}} for t in self.items[path.split("/")[2]])

    def post(self, path, body):
        self.posts.append((path, body))
        if path == "/me/playlists":
            pl = {"id": "new", "name": body["name"], "owner": {"id": "me"}, "external_urls": {"spotify": "u"}}
            self.playlists.append(pl)
            self.items["new"] = []
            return pl
        self.items[path.split("/")[2]] += [u.split(":")[-1] for u in body["uris"]]
        return {"snapshot_id": "s"}


def test_export_creates_private_playlist_once_and_adds_only_new(tmp_path: Path):
    conn = connect(tmp_path / "db.sqlite")
    for tid in ("t1", "t2", "t3"):
        upsert_track(conn, track(tid))
    conn.executemany(
        "INSERT INTO reviews (track_id, playlist, verdict) VALUES (?, 'P', ?)",
        [("t1", "add"), ("t2", "no"), ("t3", "add")],
    )
    sp = FakeSpotify()
    assert export_approved(sp, conn, "P") == ("u", 2)
    assert sp.posts[0][1]["public"] is False
    assert sp.items["new"] == ["t1", "t3"]
    assert export_approved(sp, conn, "P") == ("u", 0)  # Rerun: no new playlist, no duplicates.
    assert sum(path == "/me/playlists" for path, _ in sp.posts) == 1


def test_batch_export_adds_sort_batch_minus_rejected_and_present(tmp_path: Path):
    conn = connect(tmp_path / "db.sqlite")
    for tid in ("rev_add", "rev_no", "b_hi", "b_lo", "in_pl"):
        upsert_track(conn, track(tid))
    conn.execute("INSERT INTO playlists (id, name, owner_id) VALUES ('p', 'P', 'me')")
    conn.execute("INSERT INTO playlist_items (playlist_id, position, track_id) VALUES ('p', 0, 'in_pl')")
    conn.executemany(
        "INSERT INTO reviews (track_id, playlist, verdict) VALUES (?, 'P', ?)",
        [("rev_add", "add"), ("rev_no", "no")],
    )
    conn.execute("CREATE TABLE sort_batches (playlist TEXT, track_id TEXT, score REAL)")
    conn.executemany(
        "INSERT INTO sort_batches VALUES ('P', ?, ?)",
        [("rev_add", 0.9), ("rev_no", 0.95), ("b_lo", 0.6), ("b_hi", 0.8), ("in_pl", 0.99)],
    )
    assert approved(conn, "P") == ["rev_add"]
    assert approved(conn, "P", batch=True) == ["rev_add", "b_hi", "b_lo"]
