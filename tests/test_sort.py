from pathlib import Path

import numpy as np
import pytest

from spotify_organizer import sort
from spotify_organizer.db import connect, upsert_track
from tests.test_rank import make_lib
from tests.test_sync import track


def add_playlist(conn, pid, name, owner, track_ids):
    conn.execute("INSERT INTO playlists (id, name, owner_id) VALUES (?, ?, ?)", (pid, name, owner))
    conn.executemany(
        "INSERT INTO playlist_items (playlist_id, position, track_id) VALUES (?, ?, ?)",
        [(pid, i, t) for i, t in enumerate(track_ids)],
    )


def test_candidates_are_recent_likes_in_no_owned_playlist(tmp_path: Path):
    conn = connect(tmp_path / "db.sqlite")
    for tid in ["mine", "followed", "free", "old"]:
        upsert_track(conn, track(tid))
    add_playlist(conn, "p1", "Mine", "me", ["mine"])
    add_playlist(conn, "p2", "Followed", "someone", ["followed"])
    conn.executemany(
        "INSERT INTO liked VALUES (?, datetime('now', ?))",
        [("mine", "-1 days"), ("followed", "-1 days"), ("free", "-1 days"), ("old", "-2000 days")],
    )
    # A track in someone else's playlist is still unsorted for this user.
    assert sort.candidates(conn, ["Mine"], days=1095) == ["followed", "free"]


def test_set_targets_rejects_unknown_names(tmp_path: Path):
    conn = connect(tmp_path / "db.sqlite")
    add_playlist(conn, "p1", "Disco Vibes", "me", [])
    assert sort.set_targets(conn, ["disco vibes"]) == ["Disco Vibes"]
    with pytest.raises(SystemExit, match="Nope"):
        sort.set_targets(conn, ["Nope"])
    assert sort.targets(conn) == ["Disco Vibes"]


def test_assign_gives_each_song_its_best_playlists_above_the_median_member():
    rng = np.random.default_rng(0)
    axis = np.eye(8)

    def around(name, direction, n):
        return {f"{name}{i}": direction + 0.1 * rng.normal(size=8) for i in range(n)}

    seeds_a, seeds_b = around("a", axis[0], 20), around("b", axis[1], 20)
    near_a, between = around("near_a", axis[0], 100), around("mid", (axis[0] + axis[1]) / 2, 10)
    far = around("far", axis[2], 30)
    vecs = seeds_a | seeds_b | near_a | between | far
    lib = make_lib({t: 0.1 for t in vecs}, {t: (126.0, 4.0) for t in vecs})
    lib.effnet, lib.center = vecs, np.zeros(8)
    cands = list(near_a | between | far)
    batches = {
        b.playlist: b
        for b in sort.assign(
            {"A": sort.score(lib, list(seeds_a), cands), "B": sort.score(lib, list(seeds_b), cands)}, cands
        )
    }
    in_a = {t for t, _ in batches["A"].picks}
    assert not any(t.startswith("far") for t in in_a)
    # About half of the songs like A's members are at least as typical as A's median track.
    assert 30 <= sum(t.startswith("near_a") for t in in_a) <= 70
    assert [q for _, q in batches["A"].picks] == sorted((q for _, q in batches["A"].picks), reverse=True)


def test_assign_limits_songs_to_max_playlists(monkeypatch):
    monkeypatch.setattr(sort, "MAX_PLAYLISTS", 1)
    flat = {k: np.zeros(2) for k in ("effnet", "harsh", "vibe")}
    scores = {
        "A": flat | {"percentile": np.array([0.9, 0.6])},
        "B": flat | {"percentile": np.array([0.8, 0.7])},
    }
    batches = {b.playlist: [t for t, _ in b.picks] for b in sort.assign(scores, ["x", "y"])}
    assert batches == {"A": ["x"], "B": ["y"]}


def test_spot_check_spreads_from_best_to_cutoff_and_skips_reviewed():
    picks = [(f"t{i}", 10.0 - i) for i in range(30)]
    batch = sort.Batch("P", 20, picks, {t: {"effnet": 0, "harsh": 0, "vibe": s} for t, s in picks})
    spot = sort.spot_check(batch, done={"t0"})
    ids = [p["track_id"] for p in spot]
    assert len(ids) == sort.SPOT_CHECK and ids[0] == "t1" and ids[-1] == "t29"
