import numpy as np

from spotify_organizer.discover import kmeans


def test_kmeans_separates_distinct_groups():
    rng = np.random.default_rng(0)
    a = np.eye(4)[0] + 0.05 * rng.normal(size=(20, 4))
    b = np.eye(4)[1] + 0.05 * rng.normal(size=(20, 4))
    x = np.vstack([a, b])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    labels, _ = kmeans(x, 2, seed=0)
    assert len(set(labels[:20])) == 1 and len(set(labels[20:])) == 1 and labels[0] != labels[20]
