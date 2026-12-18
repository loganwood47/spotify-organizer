import json
from pathlib import Path

import numpy as np
import pytest

from spotify_organizer.db import connect, upsert_track
from spotify_organizer.rank import SCHEMA, Library, record_reviews, signals, song_key
from tests.test_sync import track

ARTISTS = json.dumps([{"id": "a", "name": "FISHER"}])


@pytest.mark.parametrize(
    "name",
    [
        "Favour",
        "Favour - Extended Mix",
        "Favour (Extended Mix)",
        "Favour - Radio Edit",
        "Favour (feat. Tones And I)",
    ],
)
def test_song_key_matches_versions(name):
    assert song_key(name, ARTISTS) == ("fisher", "favour")


def test_song_key_keeps_remixes_distinct():
    assert song_key("Favour - Chris Lake Remix", ARTISTS) != ("fisher", "favour")


def test_harsh_penalty_only_above_playlist_range():
    unit = np.array([1.0, 0.0])
    ids = ["s1", "s2", "s3", "soft", "harsh"]
    harsh = {"s1": 0.1, "s2": 0.2, "s3": 0.3, "soft": 0.25, "harsh": 0.9}
    lib = Library({t: unit for t in ids}, {t: unit for t in ids}, harsh, {})
    out = signals(lib, ["s1", "s2", "s3"], ["soft", "harsh"])
    assert out["combined"][0] == 0.0  # Inside the playlist's range: no penalty.
    assert out["combined"][1] < 0.0


def test_record_reviews_maps_positions_to_latest_round(tmp_path: Path):
    conn = connect(tmp_path / "db.sqlite")
    conn.executescript(SCHEMA)
    for tid in ("t1", "t2"):
        upsert_track(conn, track(tid))
    for rnd, tid in ((2, "t1"), (3, "t2")):
        conn.execute(
            "INSERT INTO suggestions (playlist, round, position, track_id, kind) "
            "VALUES ('P', ?, 1, ?, 'top')",
            (rnd, tid),
        )
    assert record_reviews(conn, "P", ["1=no:too harsh"]) == 3
    assert tuple(conn.execute("SELECT track_id, verdict, note FROM reviews").fetchone()) == (
        "t2",
        "no",
        "too harsh",
    )
    with pytest.raises(SystemExit):
        record_reviews(conn, "P", ["1=maybe"])
