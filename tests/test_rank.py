import json
from pathlib import Path

import numpy as np
import pytest

from spotify_organizer import rank
from spotify_organizer.db import connect, upsert_track
from spotify_organizer.rank import SCHEMA, Library, ensure_schema, record_reviews, signals, song_key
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


def make_lib(
    harsh: dict[str, float], bpm: dict[str, tuple[float, float]], age: dict[str, float] | None = None
) -> Library:
    moods = {t: {"aggressive": h} for t, h in harsh.items()}
    age = {t: 1.0 for t in harsh} | (age or {})
    return Library({t: np.array([1.0, 0.0]) for t in harsh}, moods, bpm, age)


def test_harsh_penalty_only_above_playlist_range():
    harsh = {"s1": 0.1, "s2": 0.2, "s3": 0.3, "soft": 0.25, "harsh": 0.9}
    lib = make_lib(harsh, {t: (126.0, 4.0) for t in harsh})
    out = signals(lib, ["s1", "s2", "s3"], ["soft", "harsh"])
    assert out["harsh_penalty"][0] == 0.0  # Inside the playlist's range: no penalty.
    assert out["harsh_penalty"][1] > 0.0
    assert out["combined"][1] < out["combined"][0]


def test_bpm_penalty_skips_low_confidence_detections():
    bpm = {"s1": (124.0, 4.0), "s2": (126.0, 4.0), "s3": (128.0, 4.0)}
    bpm |= {"in": (127.0, 4.0), "slow": (112.0, 4.0), "misread": (67.0, 1.4)}
    lib = make_lib({t: 0.1 for t in bpm}, bpm)
    out = signals(lib, ["s1", "s2", "s3"], ["in", "slow", "misread"])
    assert out["bpm_penalty"].tolist()[0] == 0.0
    assert out["bpm_penalty"][1] > 0.0
    assert out["bpm_penalty"][2] == 0.0  # Low confidence: probably a half-time misread.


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


def test_recency_ranks_newer_like_higher_at_equal_vibe():
    ids = ["s1", "s2", "new", "old"]
    lib = make_lib({t: 0.1 for t in ids}, {t: (126.0, 4.0) for t in ids}, {"new": 0.5, "old": 8.0})
    out = signals(lib, ["s1", "s2"], ["new", "old"])
    assert out["vibe"][0] == out["vibe"][1]
    assert out["combined"][0] > out["combined"][1]


def test_build_round_adds_best_old_fits_as_throwbacks(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rank, "TOP", 1)
    monkeypatch.setattr(rank, "BOUNDARY", 0)
    conn = connect(tmp_path / "db.sqlite")
    ids = ["seed", "new", "old_close", "old_mid", "old_far"]
    for tid in ids:
        upsert_track(conn, track(tid))
    angle = {"seed": 0.0, "new": 0.6, "old_close": 0.1, "old_mid": 0.3, "old_far": 1.2}
    lib = make_lib(
        {t: 0.1 for t in ids},
        {t: (126.0, 4.0) for t in ids},
        {"new": 0.1} | {t: 6.0 for t in ids if t.startswith("old")},
    )
    lib.effnet = {t: np.array([np.cos(a), np.sin(a)]) for t, a in angle.items()}
    lib.center = np.zeros(2)  # Test throwback selection only, not centering.
    picks = rank.build_round(conn, lib, "P", ["seed"], ids[1:])
    assert [(p["track_id"], p["kind"]) for p in picks] == [
        ("new", "top"),  # Lower vibe than old_close, but the recency bonus puts it first.
        ("old_close", "throwback"),
        ("old_mid", "throwback"),
    ]


def test_ensure_schema_migrates_kind_check(tmp_path: Path):
    conn = connect(tmp_path / "db.sqlite")
    upsert_track(conn, track("t1"))
    conn.execute(SCHEMA.replace(", 'throwback', 'spot'", ""))
    conn.execute(
        "INSERT INTO suggestions (playlist, round, position, track_id, kind) VALUES ('P', 2, 1, 't1', 'top')"
    )
    ensure_schema(conn)
    conn.execute(
        "INSERT INTO suggestions (playlist, round, position, track_id, kind) "
        "VALUES ('P', 3, 1, 't1', 'throwback')"
    )
    assert [r[0] for r in conn.execute("SELECT kind FROM suggestions ORDER BY round")] == ["top", "throwback"]


def test_centering_ignores_sound_that_all_tracks_share():
    shared = np.array([10.0, 0.0, 0.0])  # Every track is "house".
    vec = {"seed": [0, 1, 0], "same": [0, 0.9, 0.1], "other": [0, 0, 1], "pad": [0, -1, -1]}
    ids = list(vec)
    lib = make_lib({t: 0.1 for t in ids}, {t: (126.0, 4.0) for t in ids})
    lib.effnet = {t: shared + np.array(v, dtype=float) for t, v in vec.items()}
    out = signals(lib, ["seed"], ["same", "other"])
    assert out["effnet"][0] > 0.5 > out["effnet"][1]
