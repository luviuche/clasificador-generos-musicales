import numpy as np

from clasificador_generos_musicales import classic, evaluate


def test_aggregate_tracks_averages_segments():
    proba = np.array([[0.9, 0.1], [0.3, 0.7], [0.2, 0.8], [0.4, 0.6]])
    tracks = np.array(["a", "a", "b", "b"])
    y = np.array([0, 0, 1, 1])
    p, y_t, ids = evaluate.aggregate_tracks(proba, tracks, y)
    np.testing.assert_allclose(p, [[0.6, 0.4], [0.3, 0.7]])
    assert list(y_t) == [0, 1] and list(ids) == ["a", "b"]


def test_tune_on_separable_data():
    rng = np.random.default_rng(0)
    n_tracks, segs = 60, 5
    y_track = np.arange(n_tracks) % 3
    y = np.repeat(y_track, segs)
    X = rng.normal(size=(len(y), 4)) + 3 * y[:, None]
    groups = np.repeat([f"t{i}" for i in range(n_tracks)], segs)
    pipe, grid = classic.model_zoo()["SVM-RBF"]
    r = classic.tune("SVM-RBF", pipe, {"clf__C": [1]}, X, y, groups)
    assert r.cv_mean > 0.9
    assert r.estimator.predict_proba(X).shape == (len(y), 3)
