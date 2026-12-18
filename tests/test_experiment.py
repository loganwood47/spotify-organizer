import numpy as np

from spotify_organizer.experiment import auc, cross_validate


def test_auc_perfect_and_tied():
    labels = np.array([True, True, False, False])
    assert auc(np.array([0.9, 0.8, 0.2, 0.1]), labels) == 1.0
    assert auc(np.array([0.5, 0.5, 0.5, 0.5]), labels) == 0.5


def test_cross_validate_scores_each_signal():
    good = {f"p{i}": 1.0 for i in range(20)} | {f"n{i}": 0.0 for i in range(40)}

    def signal_fn(seeds, cands):
        assert not set(seeds) & set(cands)  # Hidden tracks are never seeds.
        return {"good": np.array([good[t] for t in cands]), "flat": np.zeros(len(cands))}

    result = cross_validate(signal_fn, [f"p{i}" for i in range(20)], [f"n{i}" for i in range(40)], 5, 0)
    assert result["good"]["r_precision"] == 1.0 and result["good"]["auc"] == 1.0
    assert result["flat"]["auc"] == 0.5
    assert 0 < result["random"]["r_precision"] < 0.2
