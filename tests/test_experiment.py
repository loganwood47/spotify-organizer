import numpy as np

from spotify_organizer.experiment import TrackSet, auc, cross_validate


def test_auc_perfect_and_tied():
    labels = np.array([True, True, False, False])
    assert auc(np.array([0.9, 0.8, 0.2, 0.1]), labels) == 1.0
    assert auc(np.array([0.5, 0.5, 0.5, 0.5]), labels) == 0.5


def test_cross_validate_separable_clusters_score_high():
    rng = np.random.default_rng(0)

    def unit(center):
        v = center + rng.normal(0, 0.05, 8)
        return v / np.linalg.norm(v)

    pos_c, neg_c = np.eye(8)[0], np.eye(8)[1]
    vectors = {f"p{i}": unit(pos_c) for i in range(20)} | {f"n{i}": unit(neg_c) for i in range(40)}
    tracks = TrackSet([f"p{i}" for i in range(20)], [f"n{i}" for i in range(40)])
    result = cross_validate(vectors, tracks, folds=5, seed=0)
    assert result["centroid"]["r_precision"] == 1.0
    assert result["knn"]["auc"] == 1.0
    assert 0 < result["random"]["r_precision"] < 0.2
